The icl/ Rust workspace, test-first.

- icl/ Cargo workspace (pinned toolchain, rust-toolchain.toml), crates added only as needed (icl-core, icl-provider, icl-cli first).
- The run record: model id and revision or digest, quantization, backend and version, seed, sampling settings, context length, exact prompt and raw response; written as JSONL.
- A provider for an OpenAI-compatible local API (Ollama, llama-server) behind a trait, with a fake provider for tests; no network in the default tests.
- just icl-* recipes; just check runs the Rust tests and just warnings; design.md D40 onward; README section.