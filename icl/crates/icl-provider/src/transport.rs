//! HTTP as two calls, so the provider can be tested without a network.

use crate::ProviderError;

/// GET and POST against a base URL; each returns the response body.
pub trait Transport {
    fn get(&self, url: &str) -> Result<String, ProviderError>;
    fn post_json(&self, url: &str, body: &str) -> Result<String, ProviderError>;
}

/// Plain HTTP with ureq (local servers only: no TLS is built in).
#[derive(Debug, Default, Clone, Copy)]
pub struct Ureq;

impl Transport for Ureq {
    fn get(&self, url: &str) -> Result<String, ProviderError> {
        let response = ureq::get(url).call().map_err(transport)?;
        read(response)
    }

    fn post_json(&self, url: &str, body: &str) -> Result<String, ProviderError> {
        let response = ureq::post(url)
            .header("Content-Type", "application/json")
            .send(body)
            .map_err(transport)?;
        read(response)
    }
}

fn read(mut response: ureq::http::Response<ureq::Body>) -> Result<String, ProviderError> {
    response.body_mut().read_to_string().map_err(transport)
}

fn transport(e: ureq::Error) -> ProviderError {
    ProviderError::Transport(e.to_string())
}
