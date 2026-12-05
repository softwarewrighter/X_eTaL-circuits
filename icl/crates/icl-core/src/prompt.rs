//! The prompt exactly as the experiment wrote it.

use serde::{Deserialize, Serialize};

/// Who speaks in a chat prompt. There is no system role: the subject
/// model sees only the experiment's own text, never an agent's system
/// prompt, tools or history (research rule 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// One turn of a chat prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// Plain text (a completions endpoint) or chat turns (a chat endpoint).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "lowercase")]
pub enum Prompt {
    Text(String),
    Chat(Vec<Message>),
}

impl Prompt {
    /// A chat prompt of one user turn.
    pub fn user(text: impl Into<String>) -> Self {
        Prompt::Chat(vec![Message {
            role: Role::User,
            content: text.into(),
        }])
    }

    /// True when there is no text to send.
    pub fn is_empty(&self) -> bool {
        match self {
            Prompt::Text(t) => t.is_empty(),
            Prompt::Chat(turns) => turns.iter().all(|m| m.content.is_empty()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_prompt_is_one_user_turn() {
        let p = Prompt::user("loved it:");
        assert_eq!(
            p,
            Prompt::Chat(vec![Message {
                role: Role::User,
                content: "loved it:".into()
            }])
        );
    }

    #[test]
    fn serializes_with_kind_and_value() {
        let json = serde_json::to_string(&Prompt::Text("a\nb".into())).unwrap();
        assert_eq!(json, r#"{"kind":"text","value":"a\nb"}"#);
        let chat = serde_json::to_string(&Prompt::user("x")).unwrap();
        assert_eq!(
            chat,
            r#"{"kind":"chat","value":[{"role":"user","content":"x"}]}"#
        );
    }

    #[test]
    fn a_system_role_is_refused() {
        let json = r#"{"kind":"chat","value":[{"role":"system","content":"x"}]}"#;
        assert!(serde_json::from_str::<Prompt>(json).is_err());
    }

    #[test]
    fn empty_prompts_are_seen() {
        assert!(Prompt::Text(String::new()).is_empty());
        assert!(Prompt::user("").is_empty());
        assert!(!Prompt::user("a").is_empty());
    }
}
