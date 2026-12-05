//! Request bodies for the OpenAI-compatible endpoints.

use icl_core::{Prompt, Sampling};
use serde_json::{Map, Value, json};

use crate::{ProviderError, Request};

/// The endpoint a request goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    /// `/v1/chat/completions`: chat prompts.
    Chat,
    /// `/v1/completions`: plain-text prompts.
    Completions,
}

impl Endpoint {
    pub fn path(self) -> &'static str {
        match self {
            Endpoint::Chat => "/v1/chat/completions",
            Endpoint::Completions => "/v1/completions",
        }
    }

    /// `chat` or `completions`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "chat" => Some(Endpoint::Chat),
            "completions" => Some(Endpoint::Completions),
            _ => None,
        }
    }
}

/// The JSON body for the request at the endpoint. A chat endpoint
/// takes a chat prompt and a completions endpoint a text one.
pub fn body(endpoint: Endpoint, request: &Request) -> Result<Value, ProviderError> {
    let mut map = Map::new();
    map.insert("model".into(), json!(request.model));
    match (endpoint, &request.prompt) {
        (Endpoint::Chat, Prompt::Chat(turns)) => map.insert("messages".into(), json!(turns)),
        (Endpoint::Completions, Prompt::Text(text)) => map.insert("prompt".into(), json!(text)),
        _ => return Err(mismatch(endpoint)),
    };
    sampling(endpoint, &request.sampling, &mut map);
    Ok(Value::Object(map))
}

fn mismatch(endpoint: Endpoint) -> ProviderError {
    let want = match endpoint {
        Endpoint::Chat => "a chat prompt",
        Endpoint::Completions => "a text prompt",
    };
    ProviderError::Request(format!("{} takes {want}", endpoint.path()))
}

fn sampling(endpoint: Endpoint, s: &Sampling, map: &mut Map<String, Value>) {
    map.insert("temperature".into(), json!(s.temperature));
    map.insert("max_tokens".into(), json!(s.max_tokens));
    map.insert("seed".into(), json!(s.seed));
    map.insert("stream".into(), json!(false));
    if let Some(k) = s.top_logprobs {
        logprobs(endpoint, k, map);
    }
    if let Some(effort) = &s.reasoning_effort {
        map.insert("reasoning_effort".into(), json!(effort));
    }
}

fn logprobs(endpoint: Endpoint, k: u8, map: &mut Map<String, Value>) {
    match endpoint {
        Endpoint::Chat => {
            map.insert("logprobs".into(), json!(true));
            map.insert("top_logprobs".into(), json!(k));
        }
        Endpoint::Completions => {
            map.insert("logprobs".into(), json!(k));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(prompt: Prompt) -> Request {
        Request {
            model: "m".into(),
            prompt,
            sampling: Sampling::greedy(7, 2),
        }
    }

    #[test]
    fn chat_body() {
        let mut r = request(Prompt::user("hi"));
        r.sampling.top_logprobs = Some(3);
        r.sampling.reasoning_effort = Some("none".into());
        let b = body(Endpoint::Chat, &r).unwrap();
        assert_eq!(
            b,
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                   "temperature": 0.0, "max_tokens": 2, "seed": 7, "stream": false,
                   "logprobs": true, "top_logprobs": 3, "reasoning_effort": "none"})
        );
    }

    #[test]
    fn completions_body() {
        let mut r = request(Prompt::Text("a:".into()));
        r.sampling.top_logprobs = Some(5);
        let b = body(Endpoint::Completions, &r).unwrap();
        assert_eq!(
            b,
            json!({"model": "m", "prompt": "a:", "temperature": 0.0, "max_tokens": 2,
                   "seed": 7, "stream": false, "logprobs": 5})
        );
    }

    #[test]
    fn no_logprobs_unless_asked() {
        let b = body(Endpoint::Chat, &request(Prompt::user("hi"))).unwrap();
        assert!(b.get("logprobs").is_none() && b.get("top_logprobs").is_none());
    }

    #[test]
    fn prompt_kind_must_match_the_endpoint() {
        let err = body(Endpoint::Chat, &request(Prompt::Text("a".into()))).unwrap_err();
        assert_eq!(
            err.to_string(),
            "request: /v1/chat/completions takes a chat prompt"
        );
        assert!(body(Endpoint::Completions, &request(Prompt::user("a"))).is_err());
    }

    #[test]
    fn endpoint_names() {
        assert_eq!(Endpoint::from_name("chat"), Some(Endpoint::Chat));
        assert_eq!(
            Endpoint::from_name("completions"),
            Some(Endpoint::Completions)
        );
        assert_eq!(Endpoint::from_name("generate"), None);
    }
}
