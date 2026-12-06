#![forbid(unsafe_code)]

//! Shared test-vector harness for ML-KEM and ML-DSA.
//!
//! This crate is intentionally `std`-only: it parses ACVP JSON, reads CCTV
//! fixtures, and provides diff-friendly assertions for the algorithm crates.

pub mod cctv;

pub use cctv::{CctvFile, CctvValue, decode_byte_encode_12};
