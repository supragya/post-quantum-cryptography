//! Number-theoretic transform (NTT) engine shared by ML-KEM and ML-DSA.
//!
//! This module explains and implements the one transform both schemes use to
//! turn polynomial multiplication into coefficient-wise multiplication. The
//! butterfly schedule is shared; the *stopping depth* is not. That difference
//! is the subject of the first half of this page, because getting it wrong
//! produces a transform that looks plausible but is wrong for the standard.
//!
//! A polynomial is stored in coefficient order. [`forward`] rewrites it into
//! the NTT domain and [`inverse`] rewrites it back. Both operate in place.
//!
//! # Scope
//!
//! This module covers only the transform and the NTT-domain product. Byte
//! encoding (`ByteEncode_d`), rejection sampling, and the PKE/KEM or signature
//! control flow that call these functions live in the algorithm crates.
//! [`forward`] and [`inverse`] do not serialize anything; they move
//! coefficients within [`Poly`].
//!
//! # The ring and the factorization
//!
//! Both schemes work in
//!
//! ```text
//! R_q = Z_q[X] / (X^256 + 1).
//! ```
//!
//! The NTT splits `X^256 + 1` into factors of decreasing degree. The first
//! split uses a square root of `-1`:
//!
//! ```text
//! X^256 + 1 = (X^128 - zeta) * (X^128 + zeta),    zeta^2 = -1.
//! ```
//!
//! Each half is then split again, and again, until the factors are as small as
//! the field allows:
//!
//! ```text
//!                          X^256 + 1
//!                              |
//!               +--------------+--------------+
//!               |                             |
//!         X^128 - zeta                  X^128 + zeta
//!               |                             |
//!        +------+------+               +------+------+
//!        |             |               |             |
//!   X^64 - z1     X^64 + z1       X^64 - z2     X^64 + z2
//!        |             |               |             |
//!        ... continue splitting ...   ... continue splitting ...
//!        |             |               |             |
//!        v             v               v             v
//!   128 blocks of degree 2   <-- ML-KEM stops after 7 layers
//!   256 blocks of degree 1   <-- ML-DSA runs the 8th layer
//! ```
//!
//! A "block" is one factor of `X^256 + 1`; the coefficients inside a block are
//! the residue of the input polynomial modulo that factor. At the start of a
//! layer the polynomial is a product of blocks of degree `2 * span`, so the
//! first layer splits the single degree-256 block. Each butterfly splits a
//! block into two halves of degree `span`. `span` starts at 128 and halves
//! after every layer.
//!
//! # Where each scheme stops, and why
//!
//! The stopping point is not a performance choice. It is forced by the largest
//! power of two dividing `q - 1`, because that determines which roots of unity
//! exist in `Z_q`.
//!
//! | | ML-KEM (FIPS 203) | ML-DSA (FIPS 204) |
//! |---|---|---|
//! | modulus `q` | `3329` | `8_380_417` |
//! | `q - 1` | `2^8 * 13` | `2^23 * 5 * 7 * 17` |
//! | largest power of two | `2^8` | `2^23` |
//! | primitive root | `17` | `1753` |
//! | order of `ROOT` | `256` | `512` |
//! | stopping span | `2` | `1` |
//! | final factors | 128 quadratics | 256 linear factors |
//! | NTT-domain shape | 128 blocks x 2 coefficients | 256 blocks x 1 coefficient |
//! | inverse scale | `128^-1 = 3303` | `256^-1 = 8_347_681` |
//! | pointwise multiply | `basemul` | coefficient-wise |
//!
//! **ML-KEM.** `q = 3329 = 2^8 * 13 + 1`. There are 128 primitive 256-th roots
//! of unity in `Z_q`, and no primitive 512-th root. FIPS 203 writes the
//! factorization as
//!
//! ```text
//! X^256 + 1 = product over i = 0..127 of
//!             (X^2 - 17^(2 * BitRev7(i) + 1)).
//! ```
//!
//! Every factor is quadratic, so the best the transform can do is 128
//! blocks of degree 2. The butterfly therefore stops when `span == 2`. Asking
//! for `span == 1` would require splitting `X^2 - zeta`, which needs a square
//! root of `zeta` -- a primitive 512-th root, which `Z_q` does not have.
//!
//! **ML-DSA.** `q = 8_380_417 = 2^23 * 5 * 7 * 17 + 1`. The field has
//! primitive 512-th roots, so the factorization goes all the way to linear
//! factors:
//!
//! ```text
//! X^256 + 1 = product over i = 0..255 of
//!             (X - 1753^(2 * BitRev8(i) + 1)).
//! ```
//!
//! The transform runs one more layer, down to `span == 1`, leaving 256 blocks
//! of degree 1. The NTT-domain value in each block is `f(zeta_i)`, a single
//! field element.
//!
//! # What the two NTT-domain layouts look like
//!
//! ```text
//! ML-KEM, SMALLEST_SPAN = 2:
//!
//!   +---------+---------+---------+     +-----------+
//!   | a0, a1  | a2, a3  | a4, a5  | ... | a254, a255|
//!   +---------+---------+---------+     +-----------+
//!     block 0   block 1   block 2         block 127
//!
//!   Each block is a residue modulo X^2 - zeta_i, stored as two
//!   coefficients in increasing degree order.
//!
//! ML-DSA, SMALLEST_SPAN = 1:
//!
//!   +----+----+----+     +------+
//!   | a0 | a1 | a2 | ... | a255 |
//!   +----+----+----+     +------+
//!     f(z0) f(z1) f(z2)     f(z255)
//!
//!   Each block is one field element, the evaluation at one root.
//! ```
//!
//! This layout is why pointwise multiplication is scheme-specific. ML-KEM
//! multiplies quadratic residues, so it needs [`crate::ntt::NttSpec::pointwise_multiply`]
//! implemented as `basemul` in `ml-kem`. ML-DSA multiplies one coefficient per
//! block, so its hook is a coefficient-wise multiply.
//!
//! # The butterfly, and the zeta ordering
//!
//! For a block of `span` coefficients starting at `block_start`, the forward
//! butterfly pairs index `j` with index `j + span`:
//!
//! ```text
//! lower = a[j]
//! upper = a[j + span]
//! zeta  = ZETAS[++zeta_index]
//!
//! a[j]        = lower + zeta * upper    (mod q)
//! a[j + span] = lower - zeta * upper    (mod q)
//! ```
//!
//! The inverse butterfly walks the table backwards:
//!
//! ```text
//! lower = a[j]
//! upper = a[j + span]
//! zeta  = ZETAS[zeta_index--]
//!
//! a[j]        = lower + upper           (mod q)
//! a[j + span] = (upper - lower) * zeta  (mod q)
//! ```
//!
//! After all inverse layers, every coefficient is multiplied by
//! [`NttSpec::INVERSE_SCALE`]. ML-KEM has 7 layers, so the inverse butterflies
//! accumulate a factor of `128`; ML-DSA has 8 layers, so it accumulates `256`.
//!
//! FIPS 204 prints the inverse twiddle as `(lower - upper) * (-zeta)`. Writing
//! it as `(upper - lower) * zeta` is the same field element and lets one driver
//! serve both standards.
//!
//! The table is `ZETAS[i] = ROOT^bit_reverse(i, ZETA_BITS) mod q`. Index 0 is
//! always `1` and is unused; the first block consumes index 1. The low indices
//! therefore look like this for ML-KEM:
//!
//! ```text
//! i          0      1       2        3      ...   64
//! BitRev7(i) 0     64      32       96      ...    1
//! ZETAS[i]   1   17^64   17^32   17^96    ...   17
//! ```
//!
//! The layer-by-layer bookkeeping is:
//!
//! | layer | span `len` | blocks split | zeta indices | zetas used so far |
//! |---:|---:|---:|---:|---:|
//! | 1 | 128 | 1 | 1 | 1 |
//! | 2 | 64 | 2 | 2-3 | 3 |
//! | 3 | 32 | 4 | 4-7 | 7 |
//! | 4 | 16 | 8 | 8-15 | 15 |
//! | 5 | 8 | 16 | 16-31 | 31 |
//! | 6 | 4 | 32 | 32-63 | 63 |
//! | 7 | 2 | 64 | 64-127 | 127 |
//! | 8 | 1 | 128 | 128-255 | 255 |
//!
//! ML-KEM stops after layer 7, which consumes zeta indices `1..=127`; adding
//! the unused index 0 gives 128 table entries. ML-DSA runs layer 8, consuming
//! `1..=255`; adding index 0 gives 256 entries.
//! [`NttSpec::NTT_SPEC_IS_CONSISTENT`] checks exactly this relationship:
//! `ZETAS.len() == DEGREE / SMALLEST_SPAN`.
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
//!
//! # References
//!
//! - [FIPS 203](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf),
//!   Section 4.3 and Algorithms 9-11. The factorization appears in equations
//!   (4.10)-(4.13); Appendix A holds the precomputed zetas. A landing page is
//!   available at <https://csrc.nist.gov/pubs/fips/203/final>.
//! - [FIPS 204](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf),
//!   Section 7.5 and Algorithms 41-45. The root formula is equation (7.1);
//!   Appendix B holds the zetas. A landing page is available at
//!   <https://csrc.nist.gov/pubs/fips/204/final>.
//! - [pq-crystals/kyber `ref/ntt.c`](https://github.com/pq-crystals/kyber/blob/d5b791c0c601b543233daccbae2845c6197a9e77/ref/ntt.c),
//!   the ML-KEM reference implementation at the commit pinned in
//!   `docs/PLAN.md`.
//! - [pq-crystals/dilithium `ref/ntt.c`](https://github.com/pq-crystals/dilithium/blob/d35ba3fe5449bee3e6d43e1f296c3ca818bd36be/ref/ntt.c),
//!   the ML-DSA reference implementation at the pinned commit.
//! - [C2SP/CCTV ML-KEM-512 intermediate values](https://github.com/C2SP/CCTV/blob/b88c4b206254ac543df240097e0f1fcc6a664821/ML-KEM/intermediate/ML-KEM-512.txt),
//!   used by `crates/ml-kem/tests/ntt.rs` to check `NTT(s[0])` and `NTT(e)`.
//!
//! The reference implementations store zetas in Montgomery form. The tables
//! here are canonical `[0, q)` values, matching the eager-`%` backend rather
//! than any Montgomery domain.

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

/// Placeholder for zeta index 0, which no butterfly reads.
///
/// The table is indexed by the bit-reversed zeta counter, and both directions
/// start at index 1: the forward transform consumes `ZETAS[1]` first, and the
/// inverse consumes the last entry first. Index 0 therefore exists only to
/// keep the table indexing simple. It is set to zero, which is not a root of
/// unity, so an accidental read is easier to spot than a plausible zeta.
pub const NEVER_USED: i32 = 0;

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
