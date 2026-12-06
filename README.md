# Post-Quantum Cryptography

Rust implementations of **ML-KEM (FIPS 203)** and **ML-DSA (FIPS 204)**,
built on a shared lattice core.

This repository is currently at the workspace-bootstrap stage. The
implementation plan lives in [docs/PLAN.md](docs/PLAN.md), and background notes are in
[docs/basics.md](docs/basics.md).

## Workspace layout

```text
crates/
  lattice-core/   shared field, polynomial, NTT, encoding, XOF, CT helpers
  ml-kem/         ML-KEM (FIPS 203)
  ml-dsa/         ML-DSA (FIPS 204)
  pqc-testutil/   shared ACVP/CCTV test-vector harness
vectors/
  ml-kem/         vendored ML-KEM vectors
  ml-dsa/         vendored ML-DSA vectors
```

The three library crates are `no_std` by default. `std` and `alloc` are
opt-in features; the test harness is a normal `std` crate.

## Status

- [x] Cargo workspace and crate skeleton
- [x] Shared prime-field layer (`F_q` for both moduli)
- [x] Shared polynomial layer and NTT engine (both moduli)
- [ ] ML-KEM
- [ ] ML-DSA

## Development

Install the test runner once:

```sh
cargo install cargo-nextest --locked
```

Then run the same checks CI runs:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
bash scripts/check-vectors.sh
cargo nextest run --workspace --all-features
cargo test --workspace --all-features --doc
cargo check --workspace --no-default-features
```

CI is defined in [.github/workflows/ci.yml](.github/workflows/ci.yml), with
the nextest `ci` profile in [.config/nextest.toml](.config/nextest.toml).
