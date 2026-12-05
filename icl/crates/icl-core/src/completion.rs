//! What came back, parsed from the raw response.

use serde::{Deserialize, Serialize};

/// One of the most likely tokens at a position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Alternative {
    pub token: String,
    pub logprob: f64,
}

/// A generated token, its log-probability and the top alternatives
/// the backend returned (the generated token among them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f64,
    pub top: Vec<Alternative>,
}

/// The generated text and, where the backend gives them, its tokens'
/// log-probabilities. `reasoning` holds a thinking model's reasoning,
/// which some backends return apart from the text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Completion {
    pub text: String,
    pub reasoning: Option<String>,
    pub finish_reason: Option<String>,
    pub logprobs: Option<Vec<TokenLogprob>>,
    pub usage: Option<Usage>,
}

/// The token counts the backend reported. `cached_tokens` is how much
/// of the prompt came from the server's prompt cache: log-probabilities
/// can differ slightly between a cold and a warm cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: Option<u64>,
}
