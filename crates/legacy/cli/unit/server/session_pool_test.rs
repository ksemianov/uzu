use futures_util::{FutureExt, poll};

use super::*;

const TWO_SLOTS: SessionLimits = SessionLimits {
    max_cached: 2,
    max_active: 2,
};

fn key(name: &str) -> Option<String> {
    Some(name.to_string())
}

#[tokio::test]
async fn idle_session_is_freed_before_its_replacement_is_created() {
    let pool = SessionPool::new(Arc::new("first"), TWO_SLOTS);
    let active = pool.acquire(key("a")).await;
    let second = Arc::new("second");
    let evicted = Arc::downgrade(&second);
    pool.acquire(key("b")).now_or_never().expect("B can run alongside A").session = Some(second);
    assert!(evicted.upgrade().is_some(), "B is cached");

    let replacement = pool.acquire(key("c")).now_or_never().expect("C can replace B");
    assert!(evicted.upgrade().is_none(), "free B before allocating C");
    assert!(replacement.session.is_none());
    assert_eq!(active.session.as_deref(), Some(&"first"));
}

#[tokio::test]
async fn full_cache_evicts_the_least_recently_used_session() {
    for (capacity, oldest) in [(1, "0"), (4, "1")] {
        let limits = SessionLimits {
            max_cached: capacity,
            max_active: 1,
        };
        let pool = SessionPool::new(0, limits);
        for i in 0..capacity {
            pool.acquire(key(&i.to_string())).await.session = Some(i);
        }
        // Refresh the first entry. The anonymous chat also counts towards capacity.
        assert_eq!(pool.acquire(key("0")).await.session, Some(0));
        pool.acquire(None).await.session = Some(capacity);
        assert_eq!(pool.acquire(key(oldest)).await.session, None);
    }
}

#[tokio::test]
async fn two_releases_before_either_waiter_runs_wake_both() {
    let pool = SessionPool::new("first", TWO_SLOTS);
    let a = pool.acquire(key("a")).await;
    let b = pool.acquire(key("b")).now_or_never().expect("B can use the second slot");
    let mut c = Box::pin(pool.acquire(key("c")));
    let mut d = Box::pin(pool.acquire(key("d")));
    assert!(poll!(&mut c).is_pending());
    assert!(poll!(&mut d).is_pending());
    drop(a);
    drop(b);
    // Both releases can notify C. Admitting C must wake D without waiting for C to finish.
    let _c = c.now_or_never().expect("C can use the first slot");
    let _d = d.now_or_never().expect("D can use the second slot");
}

#[tokio::test]
async fn same_key_waits_in_order_without_blocking_another_key() {
    let limits = SessionLimits {
        max_cached: 4,
        max_active: 2,
    };
    let pool = SessionPool::new("first", limits);
    let mut a = pool.acquire(key("a")).await;
    let mut next = Box::pin(pool.acquire(key("a")));
    let mut last = Box::pin(pool.acquire(key("a")));
    assert!(poll!(&mut next).is_pending());
    assert!(poll!(&mut last).is_pending());
    let b = pool.acquire(key("b")).now_or_never().expect("B can run alongside A");
    let mut c = Box::pin(pool.acquire(key("c")));
    assert!(poll!(&mut c).is_pending(), "active limit applies even with spare cache space");
    a.session = Some("updated");
    drop(a);
    assert!(poll!(&mut last).is_pending());
    assert!(poll!(&mut c).is_pending());
    let next = next.now_or_never().expect("first A waiter can resume");
    assert_eq!(next.session, Some("updated"));
    drop(b);
    assert!(c.now_or_never().is_some());
    assert!(poll!(&mut last).is_pending());
    drop(next);
    assert!(last.now_or_never().is_some());
}

#[tokio::test]
async fn cancelling_a_queued_request_frees_its_place_without_evicting_anything() {
    let limits = SessionLimits {
        max_cached: 1,
        max_active: 1,
    };
    let pool = SessionPool::new("first", limits);
    let a = pool.acquire(None).await;
    let mut cancelled = Box::pin(pool.acquire(key("b")));
    let mut next = Box::pin(pool.acquire(None));
    assert!(poll!(&mut cancelled).is_pending());
    assert!(poll!(&mut next).is_pending());
    drop(a);
    drop(cancelled);
    assert_eq!(next.now_or_never().expect("queue advanced").session, Some("first"));
}
