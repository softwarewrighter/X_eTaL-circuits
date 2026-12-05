//! The sampling settings sent with a request.

use serde::{Deserialize, Serialize};

/// How the model is asked to generate. Greedy (temperature 0) with a
/// fixed seed is the default for every experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f64,
    pub max_tokens: u32,
    pub seed: u64,
    /// How many alternatives to return with each generated token's
    /// log-probability; `None` asks for no log-probabilities.
    pub top_logprobs: Option<u8>,
    /// Sent as `reasoning_effort` when set; `"none"` turns a thinking
    /// model's reasoning off so the answer comes first.
    pub reasoning_effort: Option<String>,
}

impl Sampling {
    /// Temperature 0, the given seed and token budget, nothing else.
    pub fn greedy(seed: u64, max_tokens: u32) -> Self {
        Sampling {
            temperature: 0.0,
            max_tokens,
            seed,
            top_logprobs: None,
            reasoning_effort: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_temperature_zero() {
        let s = Sampling::greedy(7, 2);
        assert_eq!(s.temperature, 0.0);
        assert_eq!((s.seed, s.max_tokens), (7, 2));
        assert_eq!(s.top_logprobs, None);
    }
}
