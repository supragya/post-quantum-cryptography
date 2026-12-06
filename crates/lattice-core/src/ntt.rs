//! Number-theoretic transform (NTT) engine shared by ML-KEM and ML-DSA.
//!
//! Both schemes work in `Z_q[X] / (X^256 + 1)`. That ring factors into
//! `X^256 + 1 = (X^128 - zeta)(X^128 + zeta)` for a square root of `-1`, and
//! the NTT recursively splits those factors. A polynomial is stored in
//! coefficient order, and [`forward`] rewrites it into the NTT domain; [`inverse`]
//! rewrites it back.
//!
//! The two standards stop at different depths:
//!
//! - ML-KEM has `q - 1 = 2^8 * 13`, which contains only `2^8`, so the transform
//!   stops at 128 quadratic factors. The smallest butterfly span is 2.
//! - ML-DSA has `q - 1 = 2^23 * 5 * 7 * 17`, so the transform splits all the
//!   way into 256 linear factors. The smallest butterfly span is 1.
//!
//! Everything else about the butterfly schedule is shared. A [`NttSpec`]
//! supplies the modulus, the root of unity, the zeta table, the stopping
//! depth, the inverse scaling factor, and the one genuinely
//! scheme-specific operation: pointwise multiplication in the NTT domain.
//! ML-KEM multiplies pairs of coefficients inside each quadratic factor;
//! ML-DSA multiplies coefficient-by-coefficient.
//!
//! # Zeta tables
//!
//! `ZETAS[i]` is `ROOT^bit_reverse(i, ZETA_BITS) mod q`. Index 0 is always 1
//! and is never used, because the first butterfly takes `ZETAS[1]`. The tables
//! are checked-in constants so that a reviewer can audit them, and every
//! algorithm crate has a test that regenerates them from the root.
//!
//! # Contracts
//!
//! [`forward`] and [`inverse`] canonicalize their input before doing any
//! arithmetic. The pointwise multiplication hook receives NTT-domain
//! polynomials and must return canonical coefficients; callers can then pass
//! the product straight to [`inverse`].
//!
//! The arithmetic is the same eager-`%` field backend used in [`crate::field`]:
//! readable and correct, not yet constant-time. The branches there depend on
//! coefficient values and will need a constant-time backend before
//! decapsulation is exposed.

use crate::field::{self, PrimeMod};
use crate::poly::{DEGREE, Poly};

/// Parameters and the scheme-specific NTT-domain multiplication.
///
/// Implement this in the algorithm crate, not in `lattice-core`, so the
/// standard's concrete constants stay next to the code that owns them.
pub trait NttSpec {
    /// The field the polynomial coefficients live in.
    type Field: PrimeMod;

    /// The primitive root of unity the zeta table is built from.
    const ROOT: i32;

    /// Number of bits in a zeta index: 7 for ML-KEM, 8 for ML-DSA.
    const ZETA_BITS: u32;

    /// `ZETAS[i] = ROOT^bit_reverse(i, ZETA_BITS) mod q`.
    ///
    /// Index 0 is unused. The table has `DEGREE / SMALLEST_SPAN` entries.
    const ZETAS: &'static [i32];

    /// The smallest butterfly span: 2 for ML-KEM, 1 for ML-DSA.
    const SMALLEST_SPAN: usize;

    /// The factor applied after the inverse butterflies.
    ///
    /// This is `(DEGREE / 2)^-1` for ML-KEM (128^-1) and `DEGREE^-1` for
    /// ML-DSA (256^-1), because ML-KEM's inverse transform has one fewer
    /// layer.
    const INVERSE_SCALE: i32;

    /// Multiply two polynomials whose coefficients are already in the NTT
    /// domain.
    fn pointwise_multiply(lhs: &Poly, rhs: &Poly) -> Poly;

    /// Compile-time check that the table and butterfly shape agree.
    const NTT_SPEC_IS_CONSISTENT: () = {
        assert!(Self::SMALLEST_SPAN >= 1, "smallest span must be at least 1");
        assert!(
            DEGREE % (2 * Self::SMALLEST_SPAN) == 0,
            "smallest span must divide half the polynomial degree"
        );
        assert!(
            Self::ZETAS.len() == 1usize << Self::ZETA_BITS,
            "zeta table length must equal 2^ZETA_BITS"
        );
        assert!(
            Self::ZETAS.len() == DEGREE / Self::SMALLEST_SPAN,
            "zeta table length must equal DEGREE / SMALLEST_SPAN"
        );
    };
}

/// Force evaluation of [`NttSpec::NTT_SPEC_IS_CONSISTENT`] for `S`.
#[inline(always)]
fn assert_ntt_spec_is_consistent<S: NttSpec>() {
    let () = S::NTT_SPEC_IS_CONSISTENT;
}

/// Reverse the low `bit_count` bits of `value`.
///
/// This is the index permutation that turns the natural powers of the root
/// into the order the butterflies consume them. It is exposed so the zeta
/// tables can be regenerated in tests.
pub fn bit_reverse(value: u32, bit_count: u32) -> u32 {
    let mut reversed = 0;
    let mut remaining = value;

    for _ in 0..bit_count {
        reversed = (reversed << 1) | (remaining & 1);
        remaining >>= 1;
    }

    reversed
}

/// Transform a polynomial into the NTT domain, in place.
///
/// The input is canonicalized first. The output is the NTT-domain
/// representation: evaluations at the roots for ML-DSA, and coefficients of
/// the irreducible quadratic factors for ML-KEM.
pub fn forward<S: NttSpec>(polynomial: &mut Poly) {
    assert_ntt_spec_is_consistent::<S>();
    polynomial.reduce::<S::Field>();

    let mut zeta_index = 0;
    let mut span = DEGREE / 2;

    while span >= S::SMALLEST_SPAN {
        let mut block_start = 0;

        while block_start < DEGREE {
            zeta_index += 1;
            let zeta = S::ZETAS[zeta_index];

            for offset in 0..span {
                let lower_index = block_start + offset;
                let upper_index = lower_index + span;

                let twiddled = field::mul::<S::Field>(zeta, polynomial.coefficients[upper_index]);
                polynomial.coefficients[upper_index] =
                    field::sub::<S::Field>(polynomial.coefficients[lower_index], twiddled);
                polynomial.coefficients[lower_index] =
                    field::add::<S::Field>(polynomial.coefficients[lower_index], twiddled);
            }

            block_start += 2 * span;
        }

        span /= 2;
    }
}

/// Transform a polynomial out of the NTT domain, in place.
///
/// The input is canonicalized first. The result is the original polynomial
/// scaled by one: [`NttSpec::INVERSE_SCALE`] removes the factor the inverse
/// butterflies accumulate.
pub fn inverse<S: NttSpec>(polynomial: &mut Poly) {
    assert_ntt_spec_is_consistent::<S>();
    polynomial.reduce::<S::Field>();

    let mut zeta_index = S::ZETAS.len() - 1;
    let mut span = S::SMALLEST_SPAN;

    while span < DEGREE {
        let mut block_start = 0;

        while block_start < DEGREE {
            let zeta = S::ZETAS[zeta_index];
            zeta_index -= 1;

            for offset in 0..span {
                let lower_index = block_start + offset;
                let upper_index = lower_index + span;

                let lower_value = polynomial.coefficients[lower_index];
                polynomial.coefficients[lower_index] =
                    field::add::<S::Field>(lower_value, polynomial.coefficients[upper_index]);

                let difference =
                    field::sub::<S::Field>(polynomial.coefficients[upper_index], lower_value);
                polynomial.coefficients[upper_index] = field::mul::<S::Field>(zeta, difference);
            }

            block_start += 2 * span;
        }

        span *= 2;
    }

    let scale = S::INVERSE_SCALE;

    for coefficient in &mut polynomial.coefficients {
        *coefficient = field::mul::<S::Field>(scale, *coefficient);
    }
}

/// Multiply two NTT-domain polynomials.
///
/// This delegates to [`NttSpec::pointwise_multiply`], which is the only part
/// of the transform that differs between ML-KEM and ML-DSA. The inputs must
/// already be canonical NTT-domain coefficients.
pub fn pointwise_multiply<S: NttSpec>(lhs: &Poly, rhs: &Poly) -> Poly {
    assert_ntt_spec_is_consistent::<S>();
    S::pointwise_multiply(lhs, rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_reversal_matches_hand_worked_examples() {
        // 7-bit indices, as used by ML-KEM.
        assert_eq!(bit_reverse(0, 7), 0);
        assert_eq!(bit_reverse(1, 7), 64);
        assert_eq!(bit_reverse(2, 7), 32);
        assert_eq!(bit_reverse(64, 7), 1);
        assert_eq!(bit_reverse(127, 7), 127);

        // 8-bit indices, as used by ML-DSA.
        assert_eq!(bit_reverse(1, 8), 128);
        assert_eq!(bit_reverse(128, 8), 1);
        assert_eq!(bit_reverse(255, 8), 255);
    }
}
