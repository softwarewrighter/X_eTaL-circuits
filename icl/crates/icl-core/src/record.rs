//! The run record: one request to one model and its exact reply,
//! with everything needed to repeat it (research rule 2).

use serde::{Deserialize, Serialize};

use crate::{Completion, Prompt, Sampling};

/// The format name every record carries.
pub const FORMAT: &str = "icl-run-record-1";

/// The model that answered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// The name the request used, such as `qwen3:0.6b`.
    pub id: String,
    /// What pins the weights: a content digest or a revision.
    pub revision: String,
    /// Weight format and quantization, such as `gguf Q4_K_M`.
    pub quantization: String,
    pub parameters: String,
    /// The context window the backend loaded the model with.
    pub context_length: u64,
}

/// The server that ran the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendInfo {
    /// `ollama`, `llama-server`, or `fake` in tests.
    pub name: String,
    pub version: String,
    pub base_url: String,
    /// The API path the request went to, such as `/v1/chat/completions`.
    pub endpoint: String,
}

/// One request and its reply. `request_body` is the exact text sent,
/// `response_body` the exact text received; `prompt`, `sampling` and
/// `completion` are the same facts in typed form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub format: String,
    /// This tool and its version, such as `icl 0.1.0`.
    pub tool: String,
    pub model: ModelInfo,
    pub backend: BackendInfo,
    pub sampling: Sampling,
    pub prompt: Prompt,
    pub request_body: String,
    pub response_body: String,
    pub completion: Completion,
}

impl RunRecord {
    /// The metadata this record lacks; a record without its metadata
    /// is a bug, so writers refuse one with any.
    pub fn missing(&self) -> Vec<&'static str> {
        let fields = [
            ("format", self.format.as_str()),
            ("tool", &self.tool),
            ("model.id", &self.model.id),
            ("model.revision", &self.model.revision),
            ("model.quantization", &self.model.quantization),
            ("backend.name", &self.backend.name),
            ("backend.version", &self.backend.version),
            ("backend.endpoint", &self.backend.endpoint),
            ("request_body", &self.request_body),
            ("response_body", &self.response_body),
        ];
        let mut out: Vec<_> = fields
            .iter()
            .filter(|(_, v)| v.trim().is_empty())
            .map(|(k, _)| *k)
            .collect();
        if self.model.context_length == 0 {
            out.push("model.context_length");
        }
        if self.prompt.is_empty() {
            out.push("prompt");
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn sample() -> RunRecord {
        RunRecord {
            format: FORMAT.into(),
            tool: "icl 0.1.0".into(),
            model: ModelInfo {
                id: "qwen3:0.6b".into(),
                revision: "sha256:7df6b6e0".into(),
                quantization: "gguf Q4_K_M".into(),
                parameters: "751.63M".into(),
                context_length: 40960,
            },
            backend: BackendInfo {
                name: "ollama".into(),
                version: "0.40.19".into(),
                base_url: "http://localhost:11434".into(),
                endpoint: "/v1/chat/completions".into(),
            },
            sampling: Sampling::greedy(7, 2),
            prompt: Prompt::user("great movie: positive\nloved it:"),
            request_body: "{}".into(),
            response_body: "{}".into(),
            completion: Completion {
                text: " positive".into(),
                reasoning: None,
                finish_reason: Some("length".into()),
                logprobs: None,
                usage: None,
            },
        }
    }

    #[test]
    fn a_full_record_lacks_nothing() {
        assert!(sample().missing().is_empty());
    }

    #[test]
    fn missing_metadata_is_named() {
        let mut r = sample();
        r.model.revision.clear();
        r.backend.version = " ".into();
        r.model.context_length = 0;
        r.prompt = Prompt::Text(String::new());
        assert_eq!(
            r.missing(),
            [
                "model.revision",
                "backend.version",
                "model.context_length",
                "prompt"
            ]
        );
    }
}
