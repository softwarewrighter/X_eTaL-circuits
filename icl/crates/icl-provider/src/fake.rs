//! A provider that answers without a network, for tests: its reply is
//! a function of the exact request body, seed included, so the same
//! request always gets the same reply.

use icl_core::{BackendInfo, ModelInfo};
use serde_json::{Value, json};

use crate::{Endpoint, Exchange, Provider, ProviderError, Request, openai, parse};

/// The words the fake answers with.
const WORDS: [&str; 3] = ["positive", "negative", "neutral"];

/// A fake chat server with one model, `fake-model`.
#[derive(Debug, Default, Clone, Copy)]
pub struct FakeProvider;

impl Provider for FakeProvider {
    fn send(&self, request: &Request) -> Result<Exchange, ProviderError> {
        let body = openai::body(Endpoint::Chat, request)?;
        let request_body = body.to_string();
        let hash = fnv1a(request_body.as_bytes());
        let response_body = reply(hash, request.sampling.top_logprobs).to_string();
        let completion = parse::completion(Endpoint::Chat, &response_body)?;
        Ok(Exchange {
            request_body,
            response_body,
            completion,
        })
    }

    fn backend(&self) -> Result<BackendInfo, ProviderError> {
        Ok(BackendInfo {
            name: "fake".into(),
            version: crate::tool(),
            base_url: "fake://".into(),
            endpoint: Endpoint::Chat.path().into(),
        })
    }

    fn model(&self, id: &str) -> Result<ModelInfo, ProviderError> {
        if id != "fake-model" {
            return Err(ProviderError::UnknownModel(id.into()));
        }
        Ok(ModelInfo {
            id: id.into(),
            revision: "fake-revision-1".into(),
            quantization: "none".into(),
            parameters: "0".into(),
            context_length: 4096,
        })
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A chat response choosing a word by the hash; with `top_logprobs`,
/// every word with a log-probability, the chosen one highest.
fn reply(hash: u64, top_logprobs: Option<u8>) -> Value {
    let pick = (hash % WORDS.len() as u64) as usize;
    let mut choice = json!({"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": WORDS[pick]}});
    if let Some(k) = top_logprobs {
        choice["logprobs"] = json!({"content": [token(pick, k)]});
    }
    json!({"object": "chat.completion", "model": "fake-model", "choices": [choice]})
}

fn token(pick: usize, k: u8) -> Value {
    let mut order: Vec<usize> = (0..WORDS.len()).collect();
    order.sort_by_key(|&i| (i != pick, i));
    let top: Vec<Value> = order
        .iter()
        .take(usize::from(k))
        .enumerate()
        .map(|(rank, &i)| json!({"token": WORDS[i], "logprob": -0.5 - rank as f64}))
        .collect();
    json!({"token": WORDS[pick], "logprob": -0.5, "top_logprobs": top})
}

#[cfg(test)]
mod tests {
    use icl_core::{Prompt, Sampling};

    use super::*;
    use crate::run;

    fn request(seed: u64) -> Request {
        let mut sampling = Sampling::greedy(seed, 1);
        sampling.top_logprobs = Some(2);
        Request {
            model: "fake-model".into(),
            prompt: Prompt::user("loved it:"),
            sampling,
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_record() {
        let a = run(&FakeProvider, &request(7)).unwrap();
        let b = run(&FakeProvider, &request(7)).unwrap();
        assert_eq!(a, b);
        assert_eq!(
            icl_core::jsonl::to_line(&a).unwrap(),
            icl_core::jsonl::to_line(&b).unwrap()
        );
    }

    #[test]
    fn the_seed_is_part_of_the_request() {
        let replies: Vec<String> = (0..12)
            .map(|s| run(&FakeProvider, &request(s)).unwrap().completion.text)
            .collect();
        assert!(replies.iter().any(|r| r != &replies[0]), "{replies:?}");
    }

    #[test]
    fn logprobs_put_the_answer_first() {
        let r = run(&FakeProvider, &request(3)).unwrap();
        let lp = r.completion.logprobs.unwrap();
        assert_eq!(lp[0].token, r.completion.text);
        assert_eq!(lp[0].top.len(), 2);
        assert_eq!(lp[0].top[0].token, r.completion.text);
    }

    #[test]
    fn an_unknown_model_is_refused() {
        let mut req = request(1);
        req.model = "other".into();
        assert_eq!(
            run(&FakeProvider, &req).unwrap_err(),
            ProviderError::UnknownModel("other".into())
        );
    }
}
