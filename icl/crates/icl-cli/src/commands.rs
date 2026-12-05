//! What each command does.

use std::path::Path;

use icl_core::{RunRecord, jsonl};
use icl_provider::{HttpProvider, run};

use crate::args::{Command, Send};

pub fn execute(command: Command) -> Result<(), String> {
    match command {
        Command::Send(s) => send(&s),
        Command::Show(path) => show(&path),
    }
}

/// Sends the prompt; appends the record to `--out`, or prints it.
fn send(s: &Send) -> Result<(), String> {
    let provider = HttpProvider::ollama(&s.base_url, s.endpoint);
    let record = run(&provider, &s.request).map_err(|e| e.to_string())?;
    match &s.out {
        Some(path) => {
            jsonl::append(path, &record).map_err(|e| e.to_string())?;
            println!("{}", summary(&record));
        }
        None => println!("{}", jsonl::to_line(&record).map_err(|e| e.to_string())?),
    }
    Ok(())
}

fn show(path: &Path) -> Result<(), String> {
    let records = jsonl::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    records.iter().for_each(|r| println!("{}", summary(r)));
    Ok(())
}

/// One line: model, seed, the text and the first token's alternatives.
pub fn summary(r: &RunRecord) -> String {
    let first = r
        .completion
        .logprobs
        .as_ref()
        .and_then(|tokens| tokens.first())
        .map(|t| {
            let alts: Vec<String> = t
                .top
                .iter()
                .map(|a| format!("{:?} {:.3}", a.token, a.logprob))
                .collect();
            format!("  [{}]", alts.join(", "))
        })
        .unwrap_or_default();
    format!(
        "{} seed {}: {:?}{first}",
        r.model.id, r.sampling.seed, r.completion.text
    )
}
