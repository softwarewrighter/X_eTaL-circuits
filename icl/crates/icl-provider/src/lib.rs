//! Sending a prompt to a model and keeping the exchange as a run
//! record. A [`Provider`] is the model's server: [`HttpProvider`]
//! talks to an OpenAI-compatible local API (Ollama), [`FakeProvider`]
//! answers in tests without a network.

pub mod fake;
pub mod http;
pub mod ollama;
pub mod openai;
pub mod parse;
pub mod transport;

use icl_core::{BackendInfo, Completion, ModelInfo, Prompt, RunRecord, Sampling};
use thiserror::Error;

pub use fake::FakeProvider;
pub use http::HttpProvider;
pub use openai::Endpoint;

/// What to ask of which model.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub model: String,
    pub prompt: Prompt,
    pub sampling: Sampling,
}

/// One request as sent and its reply as received, with the reply
/// parsed.
#[derive(Debug, Clone, PartialEq)]
pub struct Exchange {
    pub request_body: String,
    pub response_body: String,
    pub completion: Completion,
}

#[derive(Debug, Error, PartialEq)]
pub enum ProviderError {
    #[error("transport: {0}")]
    Transport(String),
    #[error("unexpected response: {0}")]
    Response(String),
    #[error("request: {0}")]
    Request(String),
    #[error("model {0} not found on the server")]
    UnknownModel(String),
    #[error("record lacks metadata: {0}")]
    Incomplete(String),
}

/// A model server.
pub trait Provider {
    /// Sends the request and returns the exchange.
    fn send(&self, request: &Request) -> Result<Exchange, ProviderError>;
    /// The server, its version and the endpoint requests go to.
    fn backend(&self) -> Result<BackendInfo, ProviderError>;
    /// The model's revision, quantization and loaded context window.
    fn model(&self, id: &str) -> Result<ModelInfo, ProviderError>;
}

/// This tool's name and version, kept in every record.
pub fn tool() -> String {
    format!("icl {}", env!("CARGO_PKG_VERSION"))
}

/// Sends the request and returns its run record. The model is
/// described after the request, once the server has loaded it.
pub fn run(provider: &dyn Provider, request: &Request) -> Result<RunRecord, ProviderError> {
    let exchange = provider.send(request)?;
    let record = RunRecord {
        format: icl_core::FORMAT.into(),
        tool: tool(),
        model: provider.model(&request.model)?,
        backend: provider.backend()?,
        sampling: request.sampling.clone(),
        prompt: request.prompt.clone(),
        request_body: exchange.request_body,
        response_body: exchange.response_body,
        completion: exchange.completion,
    };
    match record.missing() {
        m if m.is_empty() => Ok(record),
        m => Err(ProviderError::Incomplete(m.join(", "))),
    }
}
