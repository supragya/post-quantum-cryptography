//! ML-KEM's NTT parameters and `basemul` multiplication.
//!
//! The shared driver lives in [`lattice_core::ntt`]. This module supplies the
//! ML-KEM constants from FIPS 203:
//!
//! - `q = 3329`, primitive root `17`, root order `256`.
//! - 7 butterfly layers, from span 128 down to span 2.
//! - 128 zetas, indexed by 7-bit reversal.
//! - 128 quadratic factors, so pointwise multiplication is `basemul` over
//!   coefficient pairs rather than coefficient-by-coefficient.
//!
//! `basemul` multiplies two elements of `Z_q[X] / (X^2 - zeta)`. For the pair
//! `(a0 + a1 X)(b0 + b1 X)`, using `X^2 = zeta`, the product is
//!
//! ```text
//! (a0 b0 + zeta a1 b1) + (a0 b1 + a1 b0) X
//! ```
//!
//! The second pair in each group of four uses `-zeta`, because the ring
//! factors alternate between `X^2 - zeta` and `X^2 + zeta`.

use lattice_core::field::{MlKemModulus, add, mul, sub};
use lattice_core::ntt::{NEVER_USED, NttSpec};
use lattice_core::poly::Poly;

/// ML-KEM's concrete [`NttSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlKemNtt;

/// `ZETAS[i] = 17^bit_reverse(i, 7) mod 3329`.
///
/// Index 0 is [`NEVER_USED`]. The values match FIPS 203 Appendix A; the test
/// in `tests/ntt.rs` regenerates every entry from the root and checks the
/// first entries against the appendix.
#[rustfmt::skip]
const ZETA_TABLE: [i32; 128] = [
    NEVER_USED,
    1729, 2580, 3289, 2642,  630, 1897,  848, 1062,
    1919,  193,  797, 2786, 3260,  569, 1746,  296,
    2447, 1339, 1476, 3046,   56, 2240, 1333, 1426,
    2094,  535, 2882, 2393, 2879, 1974,  821,  289,
     331, 3253, 1756, 1197, 2304, 2277, 2055,  650,
    1977, 2513,  632, 2865,   33, 1320, 1915, 2319,
    1435,  807,  452, 1438, 2868, 1534, 2402, 2647,
    2617, 1481,  648, 2474, 3110, 1227,  910,   17,
    2761,  583, 2649, 1637,  723, 2288, 1100, 1409,
    2662, 3281,  233,  756, 2156, 3015, 3050, 1703,
    1651, 2789, 1789, 1847,  952, 1461, 2687,  939,
    2308, 2437, 2388,  733, 2337,  268,  641, 1584,
    2298, 2037, 3220,  375, 2549, 2090, 1645, 1063,
     319, 2773,  757, 2099,  561, 2466, 2594, 2804,
    1092,  403, 1026, 1143, 2150, 2775,  886, 1722,
    1212, 1874, 1029, 2110, 2935,  885, 2154,
];

impl NttSpec for MlKemNtt {
    type Field = MlKemModulus;

    const ROOT: i32 = 17;
    const ZETA_BITS: u32 = 7;
    const ZETAS: &'static [i32] = &ZETA_TABLE;
    const SMALLEST_SPAN: usize = 2;
    const INVERSE_SCALE: i32 = 3303;

    fn pointwise_multiply(lhs: &Poly, rhs: &Poly) -> Poly {
        let mut result = Poly::ZERO;

        for pair_index in 0..64 {
            let base = 4 * pair_index;
            let zeta = Self::ZETAS[64 + pair_index];

            let left_0 = lhs.coefficients[base];
            let left_1 = lhs.coefficients[base + 1];
            let left_2 = lhs.coefficients[base + 2];
            let left_3 = lhs.coefficients[base + 3];

            let right_0 = rhs.coefficients[base];
            let right_1 = rhs.coefficients[base + 1];
            let right_2 = rhs.coefficients[base + 2];
            let right_3 = rhs.coefficients[base + 3];

            // First quadratic factor: X^2 = zeta.
            let zeta_times_right_1 = mul::<MlKemModulus>(zeta, right_1);
            result.coefficients[base] = add::<MlKemModulus>(
                mul::<MlKemModulus>(left_0, right_0),
                mul::<MlKemModulus>(left_1, zeta_times_right_1),
            );
            result.coefficients[base + 1] = add::<MlKemModulus>(
                mul::<MlKemModulus>(left_0, right_1),
                mul::<MlKemModulus>(left_1, right_0),
            );

            // Second quadratic factor: X^2 = -zeta.
            let zeta_times_right_3 = mul::<MlKemModulus>(zeta, right_3);
            result.coefficients[base + 2] = sub::<MlKemModulus>(
                mul::<MlKemModulus>(left_2, right_2),
                mul::<MlKemModulus>(left_3, zeta_times_right_3),
            );
            result.coefficients[base + 3] = add::<MlKemModulus>(
                mul::<MlKemModulus>(left_2, right_3),
                mul::<MlKemModulus>(left_3, right_2),
            );
        }

        result
    }
}
