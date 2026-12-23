use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use futures_util::{FutureExt, poll};
use rocket::local::asynchronous::Client;
use shoji::{
    traits::backend::{self, Error, InstanceStream, NoMetricsStream, chat_message},
    types::{
        model::{Model, ModelAccessibility, ModelSource, ModelSpecialization},
        session::chat::ChatConfig,
    },
};
use tokio_util::sync::CancellationToken;

use super::*;

// Use the real HTTP handlers and ChatSession without a model download or GPU.
#[derive(Clone, Default)]
struct Backend {
    allocated: Arc<AtomicUsize>,
    fail_next: Arc<AtomicBool>,
}

impl backend::Backend for Backend {
    fn identifier(&self) -> String {
        "test".into()
    }

    fn version(&self) -> String {
        "1".into()
    }

    fn as_chat_via_message_capable(&self) -> Option<&dyn chat_message::Backend> {
        Some(self)
    }
}

impl chat_message::Backend for Backend {
    fn instance(
        &self,
        _: String,
        _: ChatConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn chat_message::Instance>, Error>> + Send + '_>> {
        Box::pin(async { Ok(Box::new(self.clone()) as Box<dyn chat_message::Instance>) })
    }
}

struct Empty;
impl backend::State for Empty {}

impl backend::Instance for Backend {
    type StreamConfig = ChatReplyConfig;
    type StreamInput = chat_message::StreamInput;
    type StreamOutput = chat_message::Output;
    type StreamMetrics = chat_message::StreamMetrics;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn backend::State>, Error>> + Send + '_>> {
        Box::pin(async {
            if self.fail_next.swap(false, Ordering::Relaxed) {
                return Err("allocation failed".into());
            }
            self.allocated.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Empty) as Box<dyn backend::State>)
        })
    }

    fn stream<'a>(
        &'a self,
        input: &'a Self::StreamInput,
        _: &'a mut dyn backend::State,
        _: ChatReplyConfig,
        _: CancellationToken,
    ) -> Pin<Box<dyn InstanceStream<Item = Result<Self::StreamOutput, Error>, Metrics = Self::StreamMetrics> + Send + 'a>>
    {
        let output = match input.last().and_then(ChatMessage::text).as_deref() {
            Some("no output") => None,
            Some("fail") => Some(Err("test failure".into())),
            _ => Some(Ok(chat_message::Output {
                text: Some("hello".into()),
                finish_reason: Some(ChatReplyFinishReason::Stop),
                ..Default::default()
            })),
        };
        Box::pin(NoMetricsStream::new(futures_util::stream::iter(output)))
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        None
    }
}

async fn client(prefix_cache: bool) -> (Client, Backend) {
    let backend = Backend::default();
    let model = Model::external(
        "test".into(),
        "test".into(),
        "Test".into(),
        "test".into(),
        "Test".into(),
        "1".into(),
        vec![ModelSpecialization::Chat {
            supports_vision: false,
        }],
        ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: String::new(),
            },
        },
        None,
    );
    let instance = ChatInstance::new(Arc::new(backend.clone()), ChatConfig::default(), model, None).await.unwrap();
    let limits = SessionLimits {
        max_cached: 2,
        max_active: 2,
    };
    let chat = ChatState::new(instance, ThinkingSupport::Unsupported, prefix_cache, false, limits).await.unwrap();
    let server = rocket::build()
        .manage(ServerState {
            model_name: "test".into(),
        })
        .manage(Arc::new(chat))
        .mount("/v1", rocket::routes![handle_chat_completions]);
    (Client::untracked(server).await.unwrap(), backend)
}

fn initial() -> serde_json::Value {
    serde_json::json!([{"role":"user","content":"hi"}])
}

fn follow_up() -> serde_json::Value {
    serde_json::json!([
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"hello"},
        {"role":"user","content":"again"}
    ])
}

async fn send(
    client: &Client,
    key: &str,
    stream: bool,
    messages: serde_json::Value,
    expected: &str,
) {
    let request = serde_json::json!({"messages": messages, "stream": stream, "prompt_cache_key": key});
    let response = client.post("/v1/chat/completions").json(&request).dispatch().await;
    assert_eq!(response.status(), Status::Ok);
    let body = response.into_string().await.unwrap();
    assert!(body.contains(expected), "{body}");
    assert_eq!(body.contains("[DONE]"), stream);
}

#[tokio::test]
async fn unkeyed_requests_share_one_session_even_with_spare_capacity() {
    let (client, backend) = client(true).await;
    for mut body in [serde_json::json!({}), serde_json::json!({"prompt_cache_key":null})] {
        body["messages"] = initial();
        let response = client.post("/v1/chat/completions").json(&body).dispatch().await;
        assert!(response.into_string().await.unwrap().contains("hello"));
        let before = backend.allocated.load(Ordering::Relaxed);
        send(&client, "", false, follow_up(), "hello").await;
        assert_eq!(backend.allocated.load(Ordering::Relaxed), before);
    }

    let chat = client.rocket().state::<Arc<ChatState>>().unwrap();
    let mut active = chat.sessions.acquire(None).await;
    assert!(active.session.take().is_some());
    let mut queued = Box::pin(chat.sessions.acquire(Some(String::new())));
    assert!(poll!(&mut queued).is_pending());
    drop(active);
    assert!(queued.now_or_never().expect("client can retry").session.is_none());
}

#[tokio::test]
async fn disabled_prefix_cache_allocates_once_per_request_and_keeps_no_history() {
    let (client, backend) = client(false).await;
    let chat = client.rocket().state::<Arc<ChatState>>().unwrap();
    for (i, stream) in [false, true].into_iter().enumerate() {
        send(&client, "a", stream, initial(), "hello").await;
        assert_eq!(backend.allocated.load(Ordering::Relaxed), i + 1);
        assert!(chat.sessions.acquire(Some("a".into())).await.session.is_none());
    }
}

#[tokio::test]
async fn http_requests_reuse_the_right_history_and_discard_failed_turns() {
    let (client, backend) = client(true).await;
    let chat = client.rocket().state::<Arc<ChatState>>().unwrap();
    for (a, b, stream) in [("a", "b", true), ("b", "a", false)] {
        send(&client, a, stream, initial(), "hello").await;
        let failure = serde_json::json!([{"role":"user","content":"fail"}]);
        send(&client, b, !stream, failure, "test failure").await;
        let before = backend.allocated.load(Ordering::Relaxed);
        send(&client, a, !stream, follow_up(), "hello").await;
        assert_eq!(backend.allocated.load(Ordering::Relaxed), before, "the first chat should still be warm");
        assert!(chat.sessions.acquire(Some(b.into())).await.session.is_none());
    }
}

#[tokio::test]
async fn a_turn_without_a_reply_is_not_cached() {
    let (client, _) = client(true).await;
    let chat = client.rocket().state::<Arc<ChatState>>().unwrap();
    for (stream, expected) in [(false, "no_response"), (true, "[DONE]")] {
        let messages = serde_json::json!([{"role":"user","content":"no output"}]);
        send(&client, "a", stream, messages, expected).await;
        assert!(chat.sessions.acquire(Some("a".into())).await.session.is_none());
    }
}

#[tokio::test]
async fn failed_session_creation_preserves_the_recent_session_and_allows_retry() {
    let (client, backend) = client(true).await;
    send(&client, "a", false, initial(), "hello").await;
    send(&client, "b", true, initial(), "hello").await;
    backend.fail_next.store(true, Ordering::Relaxed);
    send(&client, "c", true, initial(), "allocation failed").await;
    send(&client, "b", false, follow_up(), "hello").await;
    assert_eq!(backend.allocated.load(Ordering::Relaxed), 2);
    send(&client, "c", false, initial(), "hello").await;
    assert_eq!(backend.allocated.load(Ordering::Relaxed), 3);
}
