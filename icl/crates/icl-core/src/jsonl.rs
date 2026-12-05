//! Run records as JSONL: one record per line, appended as they come.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use thiserror::Error;

use crate::RunRecord;

#[derive(Debug, Error)]
pub enum JsonlError {
    #[error("record lacks metadata: {0}")]
    Incomplete(String),
    #[error("line {line}: {message}")]
    Parse { line: usize, message: String },
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// The record as one line of JSON (no newline), refused if it lacks
/// metadata.
pub fn to_line(record: &RunRecord) -> Result<String, JsonlError> {
    let missing = record.missing();
    if !missing.is_empty() {
        return Err(JsonlError::Incomplete(missing.join(", ")));
    }
    Ok(serde_json::to_string(record)?)
}

/// Appends the record to the file, creating it if needed.
pub fn append(path: &Path, record: &RunRecord) -> Result<(), JsonlError> {
    let line = to_line(record)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{line}")?;
    Ok(())
}

/// Every record in the text, skipping blank lines.
pub fn parse(text: &str) -> Result<Vec<RunRecord>, JsonlError> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| parse_line(i + 1, l))
        .collect()
}

fn parse_line(line: usize, text: &str) -> Result<RunRecord, JsonlError> {
    serde_json::from_str(text).map_err(|e| JsonlError::Parse {
        line,
        message: e.to_string(),
    })
}

/// Every record in the file.
pub fn read(path: &Path) -> Result<Vec<RunRecord>, JsonlError> {
    parse(&std::fs::read_to_string(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::tests::sample;

    #[test]
    fn a_line_has_no_newline_and_reads_back() {
        let line = to_line(&sample()).unwrap();
        assert!(!line.contains('\n'));
        assert_eq!(parse(&line).unwrap(), vec![sample()]);
    }

    #[test]
    fn the_same_record_gives_the_same_line() {
        assert_eq!(to_line(&sample()).unwrap(), to_line(&sample()).unwrap());
    }

    #[test]
    fn an_incomplete_record_is_refused() {
        let mut r = sample();
        r.model.quantization.clear();
        let err = to_line(&r).unwrap_err().to_string();
        assert_eq!(err, "record lacks metadata: model.quantization");
    }

    #[test]
    fn a_bad_line_is_named() {
        let text = format!("{}\n\nnot json\n", to_line(&sample()).unwrap());
        let err = parse(&text).unwrap_err().to_string();
        assert!(err.starts_with("line 3: "), "{err}");
    }

    #[test]
    fn append_adds_lines() {
        let dir = std::env::temp_dir().join(format!("icl-jsonl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("runs.jsonl");
        let _ = std::fs::remove_file(&path);
        append(&path, &sample()).unwrap();
        append(&path, &sample()).unwrap();
        assert_eq!(read(&path).unwrap().len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
