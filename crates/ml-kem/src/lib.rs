#![no_std]
#![forbid(unsafe_code)]

//! ML-KEM (FIPS 203).
//!
//! The K-PKE construction, FO transform, and ML-KEM parameter sets will live
//! here, built on `lattice-core`.

pub mod ntt;

pub use ntt::MlKemNtt;
