//! Against a real local server, only when `ICL_LIVE_TESTS=1`
//! (`ICL_BASE_URL`, default `http://localhost:11434`; `ICL_MODEL`,
//! default `qwen3:0.6b`). The default tests make no network call.

use icl_core::{Prompt, RunRecord, Sampling};
use icl_provider::{Endpoint, HttpProvider, Request, run};

fn live() -> Option<(String, String)> {
    if std::env::var("ICL_LIVE_TESTS").as_deref() != Ok("1") {
        eprintln!("skipped: set ICL_LIVE_TESTS=1 to call a local server");
        return None;
    }
    let url = std::env::var("ICL_BASE_URL").unwrap_or("http://localhost:11434".into());
    let model = std::env::var("ICL_MODEL").unwrap_or("qwen3:0.6b".into());
    Some((url, model))
}

fn request(model: &str) -> Request {
    let mut sampling = Sampling::greedy(7, 3);
    sampling.top_logprobs = Some(3);
    sampling.reasoning_effort = Some("none".into());
    Request {
        model: model.into(),
        prompt: Prompt::user("great movie: positive\nawful film: negative\nloved it:"),
        sampling,
    }
}

fn cached(r: &RunRecord) -> u64 {
    r.completion
        .usage
        .as_ref()
        .and_then(|u| u.cached_tokens)
        .unwrap_or(0)
}

/// The same seed gives the same text every time, and the same
/// log-probabilities once the prompt is in the server's cache (a cold
/// cache can move them in the second or third decimal).
#[test]
fn the_same_seed_gives_the_same_reply_and_logprobs() {
    let Some((url, model)) = live() else { return };
    let provider = HttpProvider::ollama(&url, Endpoint::Chat);
    let runs: Vec<RunRecord> = (0..3)
        .map(|_| run(&provider, &request(&model)).unwrap())
        .collect();
    assert!(runs.iter().all(|r| r.missing().is_empty()));
    assert!(
        runs.iter()
            .all(|r| r.completion.text == runs[0].completion.text)
    );
    assert!(cached(&runs[1]) > 0 && cached(&runs[2]) > 0);
    assert_eq!(runs[1].completion, runs[2].completion);
    let lp = runs[1]
        .completion
        .logprobs
        .as_ref()
        .expect("chat returns logprobs");
    assert!(lp.iter().all(|t| t.top.len() == 3 && t.logprob <= 0.0));
}
