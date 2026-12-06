#![no_std]
#![forbid(unsafe_code)]

//! ML-DSA (FIPS 204).
//!
//! Key generation, signing, verification, rounding, and hint logic will live
//! here, built on `lattice-core`.

pub mod ntt;

pub use ntt::MlDsaNtt;
