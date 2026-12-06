# Contributing

Issues and pull requests are welcome. This is research software maintained on a
best-effort basis: there is no guarantee of response time, support or API
stability.

## Build and test

```text
cargo build --release --locked
cargo test --release --locked
cargo fmt --check
cargo clippy --all-targets
```

Optional Python package (needs the `mbd` binary built first; most of its tests
need a CUDA device, PyTorch or SciPy and skip or fail without them):

```text
python -m venv target/venv
target/venv/bin/python -m pip install -e gpu      # Scripts/python on Windows
target/venv/bin/python -c "import catalan_dggs_gpu"
```

See [`docs/TESTING.md`](docs/TESTING.md) for the full test inventory.

## Notes

- Keep numerical results reproducible: do not change recorded evidence under
  `experiments/` or `reproducibility/`; add new bundles instead.
- Zone IDs and the `urn:samavati-mbd:1:` namespace are stable identifiers; see
  [`docs/STABLE_IDS.md`](docs/STABLE_IDS.md).
- Report security-relevant problems by opening an issue without exploit details.

By contributing you agree that your contributions are licensed under the MIT
License of this repository.
