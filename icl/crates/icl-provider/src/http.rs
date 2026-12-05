//! A model behind an OpenAI-compatible HTTP API. Requests go to the
//! OpenAI-compatible endpoint; the backend's and model's facts come
//! from Ollama's own API.

use icl_core::{BackendInfo, ModelInfo};

use crate::transport::{Transport, Ureq};
use crate::{Endpoint, Exchange, Provider, ProviderError, Request, ollama, openai, parse};

/// An Ollama server (`http://localhost:11434` by default).
#[derive(Debug, Clone)]
pub struct HttpProvider<T: Transport = Ureq> {
    base_url: String,
    endpoint: Endpoint,
    transport: T,
}

impl HttpProvider<Ureq> {
    /// An Ollama server at the base URL, over plain HTTP.
    pub fn ollama(base_url: &str, endpoint: Endpoint) -> Self {
        HttpProvider::with_transport(base_url, endpoint, Ureq)
    }
}

impl<T: Transport> HttpProvider<T> {
    pub fn with_transport(base_url: &str, endpoint: Endpoint, transport: T) -> Self {
        HttpProvider {
            base_url: base_url.trim_end_matches('/').into(),
            endpoint,
            transport,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }
}

impl<T: Transport> Provider for HttpProvider<T> {
    fn send(&self, request: &Request) -> Result<Exchange, ProviderError> {
        let body = openai::body(self.endpoint, request)?;
        let request_body =
            serde_json::to_string(&body).map_err(|e| ProviderError::Request(e.to_string()))?;
        let url = self.url(self.endpoint.path());
        let response_body = self.transport.post_json(&url, &request_body)?;
        let completion = parse::completion(self.endpoint, &response_body)?;
        Ok(Exchange {
            request_body,
            response_body,
            completion,
        })
    }

    fn backend(&self) -> Result<BackendInfo, ProviderError> {
        let version = ollama::version(&self.transport.get(&self.url("/api/version"))?)?;
        Ok(BackendInfo {
            name: "ollama".into(),
            version,
            base_url: self.base_url.clone(),
            endpoint: self.endpoint.path().into(),
        })
    }

    fn model(&self, id: &str) -> Result<ModelInfo, ProviderError> {
        ollama::model_info(&self.transport.get(&self.url("/api/ps"))?, id)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use icl_core::{Prompt, Sampling};

    use super::*;
    use crate::run;

    /// Canned answers by URL; remembers what was posted.
    #[derive(Default)]
    struct Canned {
        posted: RefCell<Vec<(String, String)>>,
    }

    impl Transport for Canned {
        fn get(&self, url: &str) -> Result<String, ProviderError> {
            match url {
                "http://h:1/api/version" => {
                    Ok(include_str!("../tests/fixtures/ollama-version.json").into())
                }
                "http://h:1/api/ps" => Ok(include_str!("../tests/fixtures/ollama-ps.json").into()),
                _ => Err(ProviderError::Transport(format!("no route {url}"))),
            }
        }

        fn post_json(&self, url: &str, body: &str) -> Result<String, ProviderError> {
            self.posted.borrow_mut().push((url.into(), body.into()));
            Ok(include_str!("../tests/fixtures/ollama-chat.json").into())
        }
    }

    fn request() -> Request {
        let mut sampling = Sampling::greedy(7, 2);
        sampling.top_logprobs = Some(3);
        Request {
            model: "llama3.2:3b".into(),
            prompt: Prompt::user("great movie: positive\nawful film: negative\nloved it:"),
            sampling,
        }
    }

    #[test]
    fn a_run_records_what_was_sent_and_received() {
        let provider =
            HttpProvider::with_transport("http://h:1/", Endpoint::Chat, Canned::default());
        let record = run(&provider, &request()).unwrap();
        let posted = provider.transport.posted.borrow();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0].0, "http://h:1/v1/chat/completions");
        assert_eq!(record.request_body, posted[0].1);
        assert_eq!(
            record.response_body,
            include_str!("../tests/fixtures/ollama-chat.json")
        );
        assert_eq!(record.backend.version, "0.40.19");
        assert_eq!(record.backend.endpoint, "/v1/chat/completions");
        assert_eq!(record.model.context_length, 131072);
        assert_eq!(record.model.quantization, "gguf Q4_K_M");
        assert_eq!(record.completion.text, "...lo");
        assert!(record.missing().is_empty());
    }

    #[test]
    fn the_request_carries_no_system_prompt() {
        let provider =
            HttpProvider::with_transport("http://h:1", Endpoint::Chat, Canned::default());
        run(&provider, &request()).unwrap();
        let body: serde_json::Value =
            serde_json::from_str(&provider.transport.posted.borrow()[0].1).unwrap();
        let roles: Vec<_> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(roles, ["user"]);
    }
}
