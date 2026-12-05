//! Parsing an OpenAI-compatible response into a [`Completion`].

use icl_core::{Alternative, Completion, TokenLogprob, Usage};
use serde_json::Value;

use crate::{Endpoint, ProviderError};

/// The completion in a response body from the endpoint. Log-probabilities
/// are read in the `logprobs.content` form (each token with its
/// `top_logprobs`); any other form is refused rather than dropped.
pub fn completion(endpoint: Endpoint, body: &str) -> Result<Completion, ProviderError> {
    let json: Value = serde_json::from_str(body).map_err(|e| bad(&e.to_string()))?;
    let choice = json
        .pointer("/choices/0")
        .ok_or_else(|| bad("no choices"))?;
    let (text, reasoning) = match endpoint {
        Endpoint::Chat => (
            text_at(choice, "/message/content")?,
            optional(choice, "/message/reasoning"),
        ),
        Endpoint::Completions => (text_at(choice, "/text")?, None),
    };
    Ok(Completion {
        text,
        reasoning,
        finish_reason: optional(choice, "/finish_reason"),
        logprobs: logprobs(choice.get("logprobs"))?,
        usage: usage(json.get("usage")),
    })
}

fn bad(message: &str) -> ProviderError {
    ProviderError::Response(message.into())
}

fn text_at(value: &Value, pointer: &str) -> Result<String, ProviderError> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| bad(&format!("no text at {pointer}")))
}

fn optional(value: &Value, pointer: &str) -> Option<String> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// The token counts, when the response has them.
fn usage(value: Option<&Value>) -> Option<Usage> {
    let value = value?;
    let count = |p: &str| value.pointer(p).and_then(Value::as_u64);
    Some(Usage {
        prompt_tokens: count("/prompt_tokens")?,
        completion_tokens: count("/completion_tokens")?,
        cached_tokens: count("/prompt_tokens_details/cached_tokens"),
    })
}

fn logprobs(value: Option<&Value>) -> Result<Option<Vec<TokenLogprob>>, ProviderError> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let tokens = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("logprobs in an unknown form (no content list)"))?;
    tokens.iter().map(token).collect::<Result<_, _>>().map(Some)
}

fn token(value: &Value) -> Result<TokenLogprob, ProviderError> {
    let top = match value.get("top_logprobs").and_then(Value::as_array) {
        Some(list) => list.iter().map(alternative).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let first = alternative(value)?;
    Ok(TokenLogprob {
        token: first.token,
        logprob: first.logprob,
        top,
    })
}

fn alternative(value: &Value) -> Result<Alternative, ProviderError> {
    let token = value.get("token").and_then(Value::as_str);
    let logprob = value.get("logprob").and_then(Value::as_f64);
    match (token, logprob) {
        (Some(t), Some(l)) => Ok(Alternative {
            token: t.into(),
            logprob: l,
        }),
        _ => Err(bad("a log-probability without its token or value")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHAT: &str = include_str!("../tests/fixtures/ollama-chat.json");
    const REASONING: &str = include_str!("../tests/fixtures/ollama-chat-reasoning.json");
    const COMPLETIONS: &str = include_str!("../tests/fixtures/ollama-completions.json");

    #[test]
    fn chat_with_logprobs() {
        let c = completion(Endpoint::Chat, CHAT).unwrap();
        assert_eq!(c.text, "...lo");
        assert_eq!(c.finish_reason.as_deref(), Some("length"));
        let lp = c.logprobs.unwrap();
        assert_eq!(lp.len(), 2);
        assert_eq!(lp[0].token, "...");
        assert_eq!(lp[0].top.len(), 3);
        assert_eq!(lp[0].top[2].token, "positive");
        // Exactly the value in the response text (float_roundtrip).
        assert_eq!(lp[0].top[1].logprob, -1.9952086210250854);
        let usage = c.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (40, 2));
        assert_eq!(usage.cached_tokens, Some(0));
        assert!(lp[0].top[2].logprob < lp[0].top[0].logprob);
    }

    #[test]
    fn chat_with_reasoning_apart() {
        let c = completion(Endpoint::Chat, REASONING).unwrap();
        assert_eq!(c.text, "");
        assert_eq!(c.reasoning.as_deref(), Some("Okay"));
        assert_eq!(c.logprobs, None);
    }

    #[test]
    fn completions_without_logprobs() {
        let c = completion(Endpoint::Completions, COMPLETIONS).unwrap();
        assert_eq!(c.text, "...lo");
        assert_eq!(c.logprobs, None);
        // 40 prompt tokens, as on the chat endpoint: Ollama wraps a
        // completions prompt in the chat template (the raw text is 16).
        let usage = c.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.cached_tokens), (40, Some(39)));
    }

    #[test]
    fn unknown_logprob_form_is_refused() {
        let body =
            r#"{"choices":[{"text":"a","logprobs":{"tokens":["a"],"token_logprobs":[-1.0]}}]}"#;
        let err = completion(Endpoint::Completions, body).unwrap_err();
        assert!(err.to_string().contains("unknown form"), "{err}");
    }

    #[test]
    fn missing_choices_is_an_error() {
        assert!(completion(Endpoint::Chat, r#"{"error":"x"}"#).is_err());
        assert!(completion(Endpoint::Chat, "not json").is_err());
    }
}
