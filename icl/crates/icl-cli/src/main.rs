//! `icl`: send a prompt to a local model and keep its run record, or
//! show the records in a JSONL file.

mod args;
mod commands;

use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match args::parse(&argv).and_then(commands::execute) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("icl: {message}");
            ExitCode::FAILURE
        }
    }
}
