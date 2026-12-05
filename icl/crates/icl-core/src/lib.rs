//! The types of an in-context-learning run: what was asked, of which
//! model, on which backend and how, and what came back, kept as one
//! run record per request in a JSONL file.

pub mod completion;
pub mod jsonl;
pub mod prompt;
pub mod record;
pub mod sampling;

pub use completion::{Alternative, Completion, TokenLogprob, Usage};
pub use prompt::{Message, Prompt, Role};
pub use record::{BackendInfo, FORMAT, ModelInfo, RunRecord};
pub use sampling::Sampling;
