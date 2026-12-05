//! What Ollama's own API says about itself and its models: the
//! OpenAI-compatible endpoints do not give a model's digest,
//! quantization or loaded context window.

use icl_core::ModelInfo;
use serde_json::Value;

use crate::ProviderError;

/// The version in the body of `GET /api/version`.
pub fn version(body: &str) -> Result<String, ProviderError> {
    let json = parse(body)?;
    json.get("version")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ProviderError::Response("no version in /api/version".into()))
}

/// The model's facts from `GET /api/ps` (the models loaded, with the
/// context window they were loaded with). The model must be loaded:
/// describe it right after a request to it.
pub fn model_info(ps_body: &str, id: &str) -> Result<ModelInfo, ProviderError> {
    let json = parse(ps_body)?;
    let entry = json
        .get("models")
        .and_then(Value::as_array)
        .and_then(|models| models.iter().find(|m| str_at(m, "/name") == id))
        .ok_or_else(|| ProviderError::UnknownModel(format!("{id} (not loaded, /api/ps)")))?;
    Ok(ModelInfo {
        id: id.into(),
        revision: prefixed("sha256:", str_at(entry, "/digest")),
        quantization: format!(
            "{} {}",
            str_at(entry, "/details/format"),
            str_at(entry, "/details/quantization_level")
        )
        .trim()
        .into(),
        parameters: str_at(entry, "/details/parameter_size").into(),
        context_length: entry
            .get("context_length")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

fn parse(body: &str) -> Result<Value, ProviderError> {
    serde_json::from_str(body).map_err(|e| ProviderError::Response(e.to_string()))
}

fn str_at<'a>(value: &'a Value, pointer: &str) -> &'a str {
    value.pointer(pointer).and_then(Value::as_str).unwrap_or("")
}

fn prefixed(prefix: &str, digest: &str) -> String {
    match digest {
        "" => String::new(),
        d => format!("{prefix}{d}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PS: &str = include_str!("../tests/fixtures/ollama-ps.json");
    const VERSION: &str = include_str!("../tests/fixtures/ollama-version.json");

    #[test]
    fn reads_the_version() {
        assert_eq!(version(VERSION).unwrap(), "0.40.19");
    }

    #[test]
    fn reads_a_loaded_model() {
        let m = model_info(PS, "qwen3:0.6b").unwrap();
        assert_eq!(
            m,
            ModelInfo {
                id: "qwen3:0.6b".into(),
                revision: "sha256:7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435"
                    .into(),
                quantization: "gguf Q4_K_M".into(),
                parameters: "751.63M".into(),
                context_length: 40960,
            }
        );
    }

    #[test]
    fn a_model_not_loaded_is_an_error() {
        let err = model_info(PS, "gemma:2b").unwrap_err();
        assert_eq!(
            err,
            ProviderError::UnknownModel("gemma:2b (not loaded, /api/ps)".into())
        );
    }
}
