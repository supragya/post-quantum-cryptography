//! Polynomials in the ring `Z_q[X] / (X^256 + 1)`.
//!
//! A [`Poly`] is a fixed-size array of 256 `i32` coefficients. The type itself
//! does not enforce a modulus, so the modulus is supplied by the caller through
//! [`PrimeMod`]. That keeps one container for both ML-KEM (`q = 3329`) and
//! ML-DSA (`q = 8_380_417`).
//!
//! Most operations expect *canonical* coefficients in `[0, q)`, because
//! [`crate::field`] subtraction and addition only stay in range under that
//! precondition. [`Poly::reduce`] canonicalizes an arbitrary polynomial, and
//! the NTT entry points call it for you. If you build a polynomial by hand,
//! reduce it before passing it to an operation that documents canonical input.
//!
//! The polynomial type is deliberately transparent: the coefficients are
//! public so sampling, encoding, and the NTT can work on them without copying.
//! That also means a `Poly` can hold a secret. `Poly` itself does not implement
//! `Debug`, and wrapper types that hold secret polynomials should not either.
//! Zeroize them before they go out of scope once the secret-handling layer
//! exists.

use crate::field::{PrimeMod, add, canonical, canonical_i64, mod_pm, neg, sub};

/// The number of coefficients in every polynomial, `n = 256`.
pub const DEGREE: usize = 256;

/// A polynomial in `Z_q[X] / (X^256 + 1)`.
///
/// This type deliberately does not implement `Debug`: the same container holds
/// public matrix entries and secret key material, so printing it wholesale is
/// an easy way to leak a key. Tests compare polynomials with `==` and report
/// the first differing coefficient themselves.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Poly {
    /// Coefficients in increasing degree order:
    /// `coefficients[i]` multiplies `X^i`.
    pub coefficients: [i32; DEGREE],
}

impl Poly {
    /// The zero polynomial.
    pub const ZERO: Self = Self {
        coefficients: [0; DEGREE],
    };

    /// Wrap an existing coefficient array.
    pub const fn from_coefficients(coefficients: [i32; DEGREE]) -> Self {
        Self { coefficients }
    }

    /// Whether every coefficient is exactly zero.
    ///
    /// A coefficient that is congruent to zero but not canonically reduced
    /// (for example `q`) makes this return `false`; call [`Self::reduce`]
    /// first when the input is not known to be canonical.
    pub fn is_zero(&self) -> bool {
        self.coefficients
            .iter()
            .all(|&coefficient| coefficient == 0)
    }

    /// `self += rhs`, coefficient-wise modulo `modulus`.
    ///
    /// Both inputs must already be canonical.
    pub fn add_assign<M: PrimeMod>(&mut self, rhs: &Self) {
        for index in 0..DEGREE {
            self.coefficients[index] = add::<M>(self.coefficients[index], rhs.coefficients[index]);
        }
    }

    /// `self -= rhs`, coefficient-wise modulo `modulus`.
    ///
    /// Both inputs must already be canonical.
    pub fn sub_assign<M: PrimeMod>(&mut self, rhs: &Self) {
        for index in 0..DEGREE {
            self.coefficients[index] = sub::<M>(self.coefficients[index], rhs.coefficients[index]);
        }
    }

    /// `self = -self`, coefficient-wise modulo `modulus`.
    ///
    /// The input must already be canonical.
    pub fn negate<M: PrimeMod>(&mut self) {
        for coefficient in &mut self.coefficients {
            *coefficient = neg::<M>(*coefficient);
        }
    }

    /// Canonicalize every coefficient into `[0, modulus)`.
    pub fn reduce<M: PrimeMod>(&mut self) {
        for coefficient in &mut self.coefficients {
            *coefficient = canonical::<M>(*coefficient);
        }
    }

    /// The infinity norm of the centered representative.
    ///
    /// Each coefficient is first mapped with `mod±`, then its absolute value
    /// is taken. The result is the largest absolute centered coefficient.
    /// ML-DSA uses this for its norm bounds; ML-KEM does not need it.
    pub fn infinity_norm<M: PrimeMod>(&self) -> i32 {
        let mut largest = 0;

        for &coefficient in &self.coefficients {
            let magnitude = mod_pm::<M>(coefficient).abs();
            if magnitude > largest {
                largest = magnitude;
            }
        }

        largest
    }
}

/// Multiply two polynomials in `Z_q[X] / (X^256 + 1)` by schoolbook
/// convolution.
///
/// This is deliberately slow: `O(n^2)` coefficient multiplications. It exists
/// as a readable oracle for the NTT and for property tests, never for
/// production use. Inputs are canonicalized first, so negative or oversized
/// coefficients are accepted.
///
/// # Negacyclic convolution
///
/// An ordinary product of two degree-255 polynomials has degree up to 510.
/// The ring relation `X^256 = -1` wraps the high half back with a minus sign:
/// a term `c_k X^k` with `k >= 256` becomes `-c_k X^(k - 256)`. If
/// `d[k] = sum_{i+j=k} a[i] b[j]` is the ordinary convolution, the result is
///
/// ```text
/// c[i] = d[i] - d[i + 256]
///      = sum_{j=0..i} a[j] b[i-j]
///        - sum_{j=i+1..255} a[j] b[256 + i - j]    (mod q).
/// ```
///
/// The minus sign on the wrapped half is what distinguishes this from cyclic
/// convolution, where the high half would be added. The loop below applies
/// that rule directly: products with `degree < DEGREE` are added, and products
/// with `degree >= DEGREE` are subtracted at `degree - DEGREE`.
///
/// The accumulation uses `i128`. With the largest modulus the field layer
/// supports, one product is about `q^2`, and summing 256 of them would not fit
/// in `i64`; `i128` keeps the reference correct without special cases.
pub fn multiply_naive<M: PrimeMod>(lhs: &Poly, rhs: &Poly) -> Poly {
    let left = lhs.coefficients.map(canonical::<M>);
    let right = rhs.coefficients.map(canonical::<M>);
    let mut accumulator = [0i128; DEGREE];

    for (left_index, &left_coefficient) in left.iter().enumerate() {
        let left_coefficient = i128::from(left_coefficient);
        if left_coefficient == 0 {
            continue;
        }

        for (right_index, &right_coefficient) in right.iter().enumerate() {
            let right_coefficient = i128::from(right_coefficient);
            if right_coefficient == 0 {
                continue;
            }

            let product = left_coefficient * right_coefficient;
            let degree = left_index + right_index;

            // X^256 = -1 in the ring, so terms that wrap around are
            // subtracted instead of added.
            if degree < DEGREE {
                accumulator[degree] += product;
            } else {
                accumulator[degree - DEGREE] -= product;
            }
        }
    }

    let mut result = Poly::ZERO;

    for (coefficient, &accumulated) in result.coefficients.iter_mut().zip(accumulator.iter()) {
        // Reduce in `i128` first. The residue is in `(-modulus, modulus)`,
        // which fits in `i64`, so `canonical_i64` can finish the job.
        let residue = accumulated % i128::from(M::MODULUS);
        *coefficient = canonical_i64::<M>(residue as i64);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{MlDsaModulus, MlKemModulus, canonical};

    fn check_coefficient_operations<M: PrimeMod>() {
        let modulus = M::MODULUS;

        let mut left = Poly::ZERO;
        left.coefficients[0] = 1;
        left.coefficients[1] = 2;
        left.coefficients[255] = modulus - 1;

        let mut right = Poly::ZERO;
        right.coefficients[0] = 3;
        right.coefficients[1] = modulus - 1;
        right.coefficients[255] = 4;

        let mut sum = left;
        sum.add_assign::<M>(&right);
        assert_eq!(sum.coefficients[0], 4);
        assert_eq!(sum.coefficients[1], 1);
        assert_eq!(sum.coefficients[255], 3);

        let mut difference = sum;
        difference.sub_assign::<M>(&right);
        assert!(difference == left);

        let mut negated = left;
        negated.negate::<M>();
        assert_eq!(negated.coefficients[0], modulus - 1);
        assert_eq!(negated.coefficients[1], modulus - 2);
        assert_eq!(negated.coefficients[255], 1);

        let mut non_canonical = Poly::ZERO;
        non_canonical.coefficients[0] = modulus + 5;
        non_canonical.coefficients[1] = -1;
        non_canonical.reduce::<M>();
        assert_eq!(non_canonical.coefficients[0], 5);
        assert_eq!(non_canonical.coefficients[1], modulus - 1);
    }

    #[test]
    fn ml_kem_coefficient_operations() {
        check_coefficient_operations::<MlKemModulus>();
    }

    #[test]
    fn ml_dsa_coefficient_operations() {
        check_coefficient_operations::<MlDsaModulus>();
    }

    fn check_naive_multiplication<M: PrimeMod>() {
        // (1 + X) * (1 - X) = 1 - X^2.
        let mut left = Poly::ZERO;
        left.coefficients[0] = 1;
        left.coefficients[1] = 1;

        let mut right = Poly::ZERO;
        right.coefficients[0] = 1;
        right.coefficients[1] = M::MODULUS - 1;

        let product = multiply_naive::<M>(&left, &right);
        assert_eq!(product.coefficients[0], 1);
        assert_eq!(product.coefficients[1], 0);
        assert_eq!(product.coefficients[2], M::MODULUS - 1);
        for index in 3..DEGREE {
            assert_eq!(product.coefficients[index], 0);
        }

        // X^255 * X = X^256 = -1.
        let mut high_power = Poly::ZERO;
        high_power.coefficients[255] = 1;
        let mut x = Poly::ZERO;
        x.coefficients[1] = 1;

        let wrapped = multiply_naive::<M>(&high_power, &x);
        assert_eq!(wrapped.coefficients[0], M::MODULUS - 1);
        for index in 1..DEGREE {
            assert_eq!(wrapped.coefficients[index], 0);
        }
    }

    #[test]
    fn ml_kem_naive_multiplication() {
        check_naive_multiplication::<MlKemModulus>();
    }

    #[test]
    fn ml_dsa_naive_multiplication() {
        check_naive_multiplication::<MlDsaModulus>();
    }

    fn check_infinity_norm<M: PrimeMod>() {
        let modulus = M::MODULUS;
        let half_modulus = (modulus - 1) / 2;

        let mut polynomial = Poly::ZERO;
        polynomial.coefficients[0] = 3;
        polynomial.coefficients[1] = canonical::<M>(-5);
        polynomial.coefficients[2] = 4;

        assert_eq!(polynomial.infinity_norm::<M>(), 5);

        // `mod±` maps both ends of the half-open interval onto the same
        // centered magnitude.
        polynomial.coefficients[3] = half_modulus;
        polynomial.coefficients[4] = canonical::<M>(-half_modulus);

        assert_eq!(polynomial.infinity_norm::<M>(), half_modulus);
    }

    #[test]
    fn ml_kem_infinity_norm() {
        check_infinity_norm::<MlKemModulus>();
    }

    #[test]
    fn ml_dsa_infinity_norm() {
        check_infinity_norm::<MlDsaModulus>();
    }
}
