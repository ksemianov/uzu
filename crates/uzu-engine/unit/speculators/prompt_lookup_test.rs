use uzu_engine_macros::uzu_test;

use super::continuation;

#[uzu_test]
fn lookup_requires_an_exact_match_and_full_draft() {
    let mut ids = (0..21).chain(1..13).collect::<Vec<_>>();
    // A pending root uses one of the eight remaining source tokens.
    assert_eq!(continuation(&ids, 12, 33, 8, 21, 12), Some(&ids[14..21]));
    assert_eq!(continuation(&ids, 12, 33, 9, 21, 12), None);
    assert_eq!(continuation(&ids, 12, 32, 9, 21, 12), Some(&ids[13..21]));
    for (returned, position) in [(11, 33), (33, 33), (34, 33), (12, 31), (12, 34)] {
        assert_eq!(continuation(&ids, returned, position, 8, 21, 12), None);
    }
    assert_eq!(continuation(&ids, 11, 33, 8, 21, 11), Some(&ids[14..21]));
    // Damage either end of the key, or put an invalid token inside the draft.
    for (i, id) in [(1, 21), (12, 21), (15, 21), (15, 1 << 32)] {
        ids[i] = id;
        assert_eq!(continuation(&ids, 12, 33, 8, 21, 12), None);
        ids[i] = i as u64;
    }
}

#[uzu_test]
fn lookup_prefers_longer_matches_then_recent_ties_unless_stale() {
    // The reply is 0..65. Two earlier copies end just before 65 and 0.
    let mut ids = (0..68).chain(1..65).chain([0, 67, 69]).chain(0..65).collect::<Vec<_>>();
    let next = |ids: &[u64]| continuation(ids, 65, ids.len() as u32 - 1, 4, 100, 12).map(|draft| draft[0]);
    assert_eq!(next(&ids), Some(0)); // Both reach the limit of 64.
    ids[68] = 99;
    assert_eq!(next(&ids), Some(65)); // The recent match is shorter.
    ids[1] = 99;
    assert_eq!(next(&ids), Some(0)); // Both match 63.
    ids[68] = 67;
    assert_eq!(next(&ids), None); // The draft repeats the replaced token.
}

#[uzu_test]
fn lookup_searches_only_recent_input() {
    let mut ids = (0..8192).chain([99]).chain(0..12).collect::<Vec<_>>();
    let found = |xs: &[u64]| continuation(xs, 13, xs.len() as u32, 8, 8192, 12).is_some();
    assert!(found(&ids));
    ids.insert(100, 25);
    assert!(!found(&ids));
}

#[uzu_test]
fn lookup_modes_respect_support_and_device_qualification() {
    use serde_json::{from_value, json};

    use super::{DFlashTfmTreeConstructionMethod::Argmax, DFlashTfmTreeShape, LookupPolicy, PromptLookupMode::*};

    let mut shape: DFlashTfmTreeShape = from_value(json!({
        "tree_budget": 16, "max_tree_depth": 4,
        "construction_method": {"type": "Weaver", "rounds": 4, "expand_per_round": 2, "expand_width": 2}
    }))
    .unwrap();
    let budget = LookupPolicy::draft_budget(true, Some(&shape));
    shape.tree_budget = 2;
    assert_eq!(LookupPolicy::draft_budget(true, Some(&shape)), Some(2));
    shape.max_tree_depth = 1;
    assert_eq!(LookupPolicy::draft_budget(true, Some(&shape)), None);
    shape.max_tree_depth = 4;
    shape.construction_method = Argmax;
    assert_eq!(LookupPolicy::draft_budget(true, Some(&shape)), None);
    assert!(LookupPolicy::draft_budget(false, None).is_some_and(|rows| rows >= 2));

    let devices = from_value::<Vec<_>>(json!([
        {"backend": "other", "device": "A"}, {"backend": "metal", "device": "B"}
    ]))
    .unwrap();
    let mut chat = json!({
        "type": "ChatCodecConfig", "prompt_template": "", "system_role_name": "", "user_role_name": "",
        "assistant_role_name": "", "eos_token": null, "bos_token": null, "default_system_prompt": null,
        "response_format": {"reasoning_pattern": null, "prefixes": [], "turn_pattern": null, "tool_calls": null}
    });
    let disabled = LookupPolicy::draft_budget(true, None);
    let codec = from_value(chat.clone()).unwrap();
    let unsupported = LookupPolicy::for_device(disabled, &codec, &devices, "metal", Some("B"), false);
    assert!(unsupported.budget_for(On).is_err());
    assert_eq!(unsupported.budget_for(Auto).unwrap(), None);
    assert_eq!(unsupported.budget_for(Off).unwrap(), None);

    let check = |codec, devices, device, custom_shape, expected_auto| {
        let codec = from_value(codec).unwrap();
        let policy = LookupPolicy::for_device(budget, &codec, devices, "metal", device, custom_shape);
        assert_eq!(policy.budget_for(Auto).unwrap(), expected_auto);
        assert_eq!(policy.budget_for(On).unwrap(), budget);
        assert_eq!(policy.budget_for(Off).unwrap(), None);
    };
    check(chat.clone(), &devices, Some("B"), false, Some(4));
    check(chat.clone(), &devices, Some("A"), false, None); // Both names must match the same entry.
    check(chat.clone(), &[], Some("B"), false, None);
    check(chat.clone(), &devices, None, false, None);
    check(chat.clone(), &devices, Some("B"), true, None);
    chat["response_format"]["reasoning_pattern"] = json!("think");
    check(chat.clone(), &devices, Some("B"), false, None);
    chat["response_format"] = json!(null);
    chat["reasoning_config"] = json!({
        "default_reasoning_effort": "low", "field_name": "think", "reasoning_effort_to_field_value": {}
    });
    check(chat, &devices, Some("B"), false, None);
}

/// Set TEST_MODEL to Qwen3.5-2B-M (standalone) or Qwen3.5-4B-M (Weaver).
/// The edit falls inside a proposed chain. Both modes must keep the correction.
#[cfg(all(backend = "metal", target_os = "macos"))]
#[uzu_test]
#[ignore]
fn copy_edit_keeps_target_correction_and_reduces_passes() {
    use super::PromptLookupMode::{Off, On};
    use crate::{
        backends::metal::Metal,
        engine::{
            Engine,
            language_model::stream::{LanguageModelInput, SamplingMethod},
        },
        tests::path::get_test_model_path,
    };

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let engine = Engine::<Metal>::new().await.unwrap();
        let model = engine.load_language_model(&get_test_model_path()).await.unwrap();
        let line = "apple bird chair day egg fish gold hand ice jump key lake milk night open park queen rain star tree \
                    unit view water year zero angle book cloud desk earth farm green house island juice king light red \
                    moon north orange paper quiet road stone table under valley white yellow zoo air bread city door \
                    east fire grass hill iron jacket kitchen leaf mountain ocean pencil river sand tower window anchor \
                    bridge clock doorbell echo flower garden horse ink jar kite lemon music nest owl plant question \
                    radio shell train umbrella violin wheel lake flame door green wind white";
        let encode = |text: &str| {
            let encoded = model.tokenizer().encode(text, false).unwrap();
            encoded.get_ids().iter().map(|&id| u64::from(id)).collect::<Vec<_>>()
        };
        let prompt = encode(&format!("<|im_start|>user\nCopy the line below exactly, replacing the word zoo with blue. \
            Return only the revised line, without quotes or commentary.\n\n{line}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let expected = encode(&line.replace(" zoo ", " blue "));
        let passes = async |mode, sampling| {
            let mut state = model.create_empty_state_with_prompt_lookup(Some(4096), 42, mode).unwrap();
            let mut options = model.default_stream_options();
            options.sampling_method = sampling;
            let mut stream = model.stream(&[LanguageModelInput::Tokens(&prompt)], &mut state, options).unwrap();
            for &id in &expected {
                assert_eq!(stream.generate().await.unwrap(), Some(id));
            }
            let count = stream.metrics().num_decode_forward_passes;
            stream.close().await.unwrap();
            drop(stream);
            assert_eq!(&state.tokens()[prompt.len()..], expected);
            count
        };
        for sampling in [SamplingMethod::Greedy, model.default_sampling_method()] {
            let baseline = passes(Off, sampling.clone()).await;
            // The unchanged spans must save more than a single eight-row pass can save.
            let lookup = passes(On, sampling).await;
            assert!(lookup + 7 < baseline, "{lookup} passes with lookup, {baseline} without");
        }
    });
}
