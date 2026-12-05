//! The command line, parsed by hand (two commands, a few flags).

use std::collections::HashMap;
use std::path::PathBuf;

use icl_core::{Prompt, Sampling};
use icl_provider::{Endpoint, Request};

pub const USAGE: &str = "usage:
  icl send --model M (--prompt TEXT | --prompt-file F) [--endpoint chat|completions]
           [--base-url URL] [--seed N] [--max-tokens N] [--top-logprobs K]
           [--reasoning-effort E] [--out FILE.jsonl]
  icl show FILE.jsonl";

#[derive(Debug, PartialEq)]
pub enum Command {
    Send(Send),
    Show(PathBuf),
}

#[derive(Debug, PartialEq)]
pub struct Send {
    pub base_url: String,
    pub endpoint: Endpoint,
    pub request: Request,
    pub out: Option<PathBuf>,
}

pub fn parse(argv: &[String]) -> Result<Command, String> {
    match argv.split_first() {
        Some((cmd, rest)) if cmd == "send" => send(&flags(rest)?).map(Command::Send),
        Some((cmd, [file])) if cmd == "show" => Ok(Command::Show(file.into())),
        _ => Err(USAGE.into()),
    }
}

fn flags(rest: &[String]) -> Result<HashMap<String, String>, String> {
    if !rest.len().is_multiple_of(2) {
        return Err(format!("every flag takes a value\n{USAGE}"));
    }
    rest.chunks(2)
        .map(|pair| match pair[0].strip_prefix("--") {
            Some(name) => Ok((name.to_owned(), pair[1].clone())),
            None => Err(format!("not a flag: {}\n{USAGE}", pair[0])),
        })
        .collect()
}

fn send(f: &HashMap<String, String>) -> Result<Send, String> {
    known(f)?;
    let endpoint_name = f.get("endpoint").map_or("chat", String::as_str);
    let endpoint =
        Endpoint::from_name(endpoint_name).ok_or(format!("no endpoint {endpoint_name}"))?;
    Ok(Send {
        base_url: f
            .get("base-url")
            .map_or("http://localhost:11434", String::as_str)
            .into(),
        endpoint,
        request: Request {
            model: f.get("model").ok_or("--model is required")?.clone(),
            prompt: prompt(f, endpoint)?,
            sampling: sampling(f)?,
        },
        out: f.get("out").map(PathBuf::from),
    })
}

const FLAGS: [&str; 10] = [
    "model",
    "prompt",
    "prompt-file",
    "endpoint",
    "base-url",
    "seed",
    "max-tokens",
    "top-logprobs",
    "reasoning-effort",
    "out",
];

fn known(f: &HashMap<String, String>) -> Result<(), String> {
    match f.keys().find(|k| !FLAGS.contains(&k.as_str())) {
        Some(k) => Err(format!("unknown flag --{k}\n{USAGE}")),
        None => Ok(()),
    }
}

/// The prompt's text, sent as is: a user turn on the chat endpoint,
/// plain text on the completions endpoint.
fn prompt(f: &HashMap<String, String>, endpoint: Endpoint) -> Result<Prompt, String> {
    let text = match (f.get("prompt"), f.get("prompt-file")) {
        (Some(t), None) => t.clone(),
        (None, Some(path)) => std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?,
        _ => return Err("give one of --prompt and --prompt-file".into()),
    };
    Ok(match endpoint {
        Endpoint::Chat => Prompt::user(text),
        Endpoint::Completions => Prompt::Text(text),
    })
}

fn sampling(f: &HashMap<String, String>) -> Result<Sampling, String> {
    let mut s = Sampling::greedy(number(f, "seed", 0)?, number(f, "max-tokens", 8)?);
    s.top_logprobs = f
        .get("top-logprobs")
        .map(|v| parse_number("top-logprobs", v))
        .transpose()?;
    s.reasoning_effort = f.get("reasoning-effort").cloned();
    Ok(s)
}

fn number<N: std::str::FromStr>(
    f: &HashMap<String, String>,
    name: &str,
    default: N,
) -> Result<N, String> {
    f.get(name).map_or(Ok(default), |v| parse_number(name, v))
}

fn parse_number<N: std::str::FromStr>(name: &str, value: &str) -> Result<N, String> {
    value
        .parse()
        .map_err(|_| format!("--{name}: not a number: {value}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(s: &str) -> Vec<String> {
        s.split(' ').map(str::to_owned).collect()
    }

    #[test]
    fn send_with_defaults() {
        let Command::Send(s) = parse(&argv("send --model m --prompt hi")).unwrap() else {
            panic!("not send")
        };
        assert_eq!(s.base_url, "http://localhost:11434");
        assert_eq!(s.endpoint, Endpoint::Chat);
        assert_eq!(s.request.prompt, Prompt::user("hi"));
        assert_eq!(s.request.sampling, Sampling::greedy(0, 8));
        assert_eq!(s.out, None);
    }

    #[test]
    fn send_with_every_flag() {
        let line = "send --model m --prompt a: --endpoint completions --base-url http://x:1 \
                    --seed 7 --max-tokens 2 --top-logprobs 5 --reasoning-effort none --out r.jsonl";
        let Command::Send(s) = parse(&argv(line)).unwrap() else {
            panic!("not send")
        };
        assert_eq!(s.endpoint, Endpoint::Completions);
        assert_eq!(s.request.prompt, Prompt::Text("a:".into()));
        let mut want = Sampling::greedy(7, 2);
        want.top_logprobs = Some(5);
        want.reasoning_effort = Some("none".into());
        assert_eq!(s.request.sampling, want);
        assert_eq!(s.out, Some(PathBuf::from("r.jsonl")));
    }

    #[test]
    fn mistakes_are_refused() {
        assert!(
            parse(&argv("send --prompt hi"))
                .unwrap_err()
                .contains("--model")
        );
        assert!(
            parse(&argv("send --model m"))
                .unwrap_err()
                .contains("--prompt")
        );
        assert!(
            parse(&argv("send --model m --prompt hi --temp 1"))
                .unwrap_err()
                .contains("--temp")
        );
        assert!(
            parse(&argv("send --model m --prompt hi --seed x"))
                .unwrap_err()
                .contains("not a number")
        );
        assert!(parse(&argv("send --model")).is_err());
        assert!(parse(&argv("frobnicate")).is_err());
    }

    #[test]
    fn show_takes_one_file() {
        assert_eq!(
            parse(&argv("show r.jsonl")).unwrap(),
            Command::Show("r.jsonl".into())
        );
    }
}
