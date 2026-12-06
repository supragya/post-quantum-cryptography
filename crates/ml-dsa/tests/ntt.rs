use std::collections::HashSet;

use lattice_core::NttSpec;
use lattice_core::PrimeMod;
use lattice_core::field::{MlDsaModulus, mul, pow};
use lattice_core::ntt::{bit_reverse, forward, inverse, pointwise_multiply};
use lattice_core::poly::{Poly, multiply_naive};
use ml_dsa::MlDsaNtt;

struct XorShift {
    state: u64,
}

impl XorShift {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        value
    }

    fn next_coefficient(&mut self) -> i32 {
        (self.next_u64() % MlDsaModulus::MODULUS as u64) as i32
    }
}

fn random_polynomial(random_source: &mut XorShift) -> Poly {
    let mut polynomial = Poly::ZERO;

    for coefficient in &mut polynomial.coefficients {
        *coefficient = random_source.next_coefficient();
    }

    polynomial
}

#[test]
fn zeta_table_matches_root_powers() {
    let mut seen = HashSet::with_capacity(MlDsaNtt::ZETAS.len());

    for (index, &zeta) in MlDsaNtt::ZETAS.iter().enumerate() {
        let exponent = u64::from(bit_reverse(index as u32, MlDsaNtt::ZETA_BITS));
        let expected = pow::<MlDsaModulus>(MlDsaNtt::ROOT, exponent);

        assert_eq!(
            zeta, expected,
            "entry {index} does not match the root power"
        );
        assert!(
            seen.insert(zeta),
            "entry {index} duplicates an earlier zeta"
        );
    }
}

#[test]
fn inverse_scale_undoes_the_transform_length() {
    // ML-DSA's transform has 8 layers, so the inverse butterflies accumulate
    // a factor of 256.
    assert_eq!(mul::<MlDsaModulus>(MlDsaNtt::INVERSE_SCALE, 256), 1);
}

#[test]
fn forward_then_inverse_is_the_identity() {
    let mut random_source = XorShift::new(0x1234_5678_9abc_def0);

    for _ in 0..4 {
        let original = random_polynomial(&mut random_source);
        let mut transformed = original;

        forward::<MlDsaNtt>(&mut transformed);
        inverse::<MlDsaNtt>(&mut transformed);

        assert!(transformed == original);
    }
}

#[test]
fn pointwise_multiplication_matches_naive_negacyclic_multiplication() {
    let mut random_source = XorShift::new(0x0f0e_0d0c_0b0a_0908);

    for _ in 0..3 {
        let left = random_polynomial(&mut random_source);
        let right = random_polynomial(&mut random_source);

        let mut left_transformed = left;
        let mut right_transformed = right;
        forward::<MlDsaNtt>(&mut left_transformed);
        forward::<MlDsaNtt>(&mut right_transformed);

        let mut product = pointwise_multiply::<MlDsaNtt>(&left_transformed, &right_transformed);
        inverse::<MlDsaNtt>(&mut product);

        assert!(product == multiply_naive::<MlDsaModulus>(&left, &right));
    }
}
