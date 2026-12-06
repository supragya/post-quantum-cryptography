#![no_std]
#![forbid(unsafe_code)]

//! Shared lattice primitives for ML-KEM and ML-DSA.
//!
//! This crate will hold the field arithmetic, polynomial containers, NTT
//! engine, bit packing, SHA-3/SHAKE wrappers, sampling helpers, and
//! constant-time utilities used by both algorithm crates.

pub mod field;
pub mod ntt;
pub mod poly;

pub use field::{MlDsaModulus, MlKemModulus, PrimeMod};
pub use ntt::{NEVER_USED, NttSpec};
pub use poly::Poly;
