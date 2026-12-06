//! Prime-field arithmetic for the two FIPS 203/204 moduli.
//!
//! Coefficients are canonical `i32` values in `[0, modulus)`. Multiplication
//! goes through `i64` and is reduced eagerly. This is the correctness-first
//! backend: it favors readable code over hand-optimized bit tricks, and it is
//! not yet constant-time. A Montgomery or Barrett backend can replace the
//! hot paths later without changing the representation or any caller.
//!
//! The `if` branches in `canonical_i64`, `add`, `sub`, and `neg` depend on
//! values that may be secret. They will be replaced by a constant-time backend
//! before ML-KEM decapsulation is wired up.
//!
//! The backend keeps every intermediate in `i32` or `i64`. The arithmetic is
//! correct for any positive odd `i32` modulus, but [`MAX_SAFE_MODULUS`] caps
//! the supported range more tightly so that a future `i32` fast path stays
//! valid. [`PrimeMod::MODULUS_IS_SAFE`] is a compile-time assertion that
//! enforces the cap, and all arithmetic routines read it, so an out-of-range
//! implementor fails to build.

/// The largest modulus the backend supports.
///
/// Two canonical coefficients are each below `MODULUS`, so `add` needs a sum
/// no larger than `2 * (MODULUS - 1)`. `add` widens to `i64` today, but the cap
/// is set so that the same sum would still fit in `i32`
/// (`MODULUS <= i32::MAX / 2 + 1`). That keeps a faster `i32` implementation
/// legal later without re-auditing every modulus. Both FIPS moduli (3329 and
/// 8_380_417) are far below the cap.
pub const MAX_SAFE_MODULUS: i32 = i32::MAX / 2 + 1;

/// The prime modulus of a field used by ML-KEM or ML-DSA.
pub trait PrimeMod: Copy + 'static {
    /// The prime modulus.
    const MODULUS: i32;

    /// Compile-time check that [`Self::MODULUS`] is usable by this backend.
    const MODULUS_IS_SAFE: () = {
        assert!(Self::MODULUS > 2, "modulus must be greater than 2");
        assert!(Self::MODULUS % 2 == 1, "modulus must be odd");
        assert!(
            Self::MODULUS <= MAX_SAFE_MODULUS,
            "modulus exceeds MAX_SAFE_MODULUS"
        );
    };
}

/// Force evaluation of [`PrimeMod::MODULUS_IS_SAFE`] for `M`.
#[inline(always)]
fn assert_modulus_is_safe<M: PrimeMod>() {
    // A bare path statement of type `()` is a no-op at runtime, but it forces
    // the compiler to evaluate the associated constant during
    // monomorphisation.
    let () = M::MODULUS_IS_SAFE;
}

/// `modulus = 3329`, the ML-KEM (FIPS 203) modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlKemModulus;

impl PrimeMod for MlKemModulus {
    const MODULUS: i32 = 3329;
}

/// `modulus = 8_380_417`, the ML-DSA (FIPS 204) modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlDsaModulus;

impl PrimeMod for MlDsaModulus {
    const MODULUS: i32 = 8_380_417;
}

/// Reduce an `i64` into `[0, modulus)`.
#[inline]
pub fn canonical_i64<M: PrimeMod>(value: i64) -> i32 {
    assert_modulus_is_safe::<M>();

    let modulus = i64::from(M::MODULUS);
    let remainder = value % modulus;

    if remainder < 0 {
        (remainder + modulus) as i32
    } else {
        remainder as i32
    }
}

/// Reduce an `i32` into `[0, modulus)`.
#[inline]
pub fn canonical<M: PrimeMod>(value: i32) -> i32 {
    canonical_i64::<M>(i64::from(value))
}

/// `lhs + rhs mod modulus`. Both inputs must already be canonical.
#[inline]
pub fn add<M: PrimeMod>(lhs: i32, rhs: i32) -> i32 {
    assert_modulus_is_safe::<M>();

    // Widen before adding. With a large modulus, two canonical values can sum
    // past `i32::MAX`, so the addition and the conditional subtraction are
    // both done in `i64`, then downcast once the result is known to be small.
    let sum = i64::from(lhs) + i64::from(rhs);
    let modulus = i64::from(M::MODULUS);

    if sum >= modulus {
        (sum - modulus) as i32
    } else {
        sum as i32
    }
}

/// `lhs - rhs mod modulus`. Both inputs must already be canonical.
#[inline]
pub fn sub<M: PrimeMod>(lhs: i32, rhs: i32) -> i32 {
    assert_modulus_is_safe::<M>();

    // Widen for the same reason as `add`: the difference always fits in `i32`
    // here, but keeping the intermediate in `i64` makes the function correct
    // even if the modulus cap is relaxed later.
    let difference = i64::from(lhs) - i64::from(rhs);
    let modulus = i64::from(M::MODULUS);

    if difference < 0 {
        (difference + modulus) as i32
    } else {
        difference as i32
    }
}

/// `-value mod modulus`. The input must already be canonical.
#[inline]
pub fn neg<M: PrimeMod>(value: i32) -> i32 {
    assert_modulus_is_safe::<M>();

    if value == 0 {
        0
    } else {
        // Widen so the subtraction cannot overflow even at the cap.
        (i64::from(M::MODULUS) - i64::from(value)) as i32
    }
}

/// `lhs * rhs mod modulus`. Both inputs must already be canonical.
#[inline]
pub fn mul<M: PrimeMod>(lhs: i32, rhs: i32) -> i32 {
    assert_modulus_is_safe::<M>();

    let product = i64::from(lhs) * i64::from(rhs);
    canonical_i64::<M>(product)
}

/// `base^exponent mod modulus`.
pub fn pow<M: PrimeMod>(base: i32, exponent: u64) -> i32 {
    assert_modulus_is_safe::<M>();

    let mut result = 1;
    let mut factor = base;
    let mut remaining_exponent = exponent;

    while remaining_exponent > 0 {
        if remaining_exponent % 2 == 1 {
            result = mul::<M>(result, factor);
        }

        factor = mul::<M>(factor, factor);
        remaining_exponent /= 2;
    }

    result
}

/// Multiplicative inverse modulo `modulus`.
///
/// Uses Fermat's little theorem: for prime `modulus` and nonzero `value`,
/// `value^(modulus - 2)` is the inverse. Returns `0` for `0`; callers that
/// require a nonzero inverse must reject zero themselves.
#[inline]
pub fn inv<M: PrimeMod>(value: i32) -> i32 {
    pow::<M>(value, (M::MODULUS - 2) as u64)
}

/// Centered representative in `[-(modulus - 1) / 2, (modulus - 1) / 2]`.
///
/// This is the `mod±` operation used by ML-DSA's norm checks. The result is
/// congruent to the input modulo `modulus`.
#[inline]
pub fn mod_pm<M: PrimeMod>(value: i32) -> i32 {
    assert_modulus_is_safe::<M>();

    let canonical_value = canonical::<M>(value);
    let half_modulus = (M::MODULUS - 1) / 2;

    if canonical_value > half_modulus {
        canonical_value - M::MODULUS
    } else {
        canonical_value
    }
}

/// Whether `value` is already in `[0, modulus)`.
#[inline]
pub fn is_canonical<M: PrimeMod>(value: i32) -> bool {
    assert_modulus_is_safe::<M>();

    (0..M::MODULUS).contains(&value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so the field tests need no RNG dependency and
    /// no `std`.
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

        fn next_coefficient<M: PrimeMod>(&mut self) -> i32 {
            (self.next_u64() % M::MODULUS as u64) as i32
        }
    }

    fn check_field_laws<M: PrimeMod>() {
        let modulus = M::MODULUS;
        let half_modulus = (modulus - 1) / 2;
        let edge_values = [
            0,
            1,
            2,
            modulus - 1,
            modulus - 2,
            half_modulus,
            half_modulus + 1,
        ];

        for &value in &edge_values {
            assert_eq!(canonical::<M>(value), value);
            assert_eq!(add::<M>(value, 0), value);
            assert_eq!(sub::<M>(value, value), 0);
            assert_eq!(add::<M>(value, neg::<M>(value)), 0);
            assert_eq!(mul::<M>(value, 1), value);
            assert_eq!(mul::<M>(value, 0), 0);
            assert_eq!(sub::<M>(add::<M>(value, 1), 1), value);

            if value != 0 {
                assert_eq!(mul::<M>(value, inv::<M>(value)), 1);
                assert_eq!(pow::<M>(value, (modulus - 1) as u64), 1);
            }
        }

        assert_eq!(canonical::<M>(modulus), 0);
        assert_eq!(canonical::<M>(-1), modulus - 1);
        assert_eq!(canonical::<M>(modulus + 1), 1);
        assert_eq!(canonical::<M>(-modulus), 0);
        assert_eq!(canonical_i64::<M>(i64::from(modulus) * 3), 0);

        let mut random_source = XorShift::new(0x9e37_79b9_7f4a_7c15);

        for _ in 0..20_000 {
            let left = random_source.next_coefficient::<M>();
            let right = random_source.next_coefficient::<M>();
            let addend = random_source.next_coefficient::<M>();

            // Commutativity.
            assert_eq!(add::<M>(left, right), add::<M>(right, left));
            assert_eq!(mul::<M>(left, right), mul::<M>(right, left));

            // Associativity.
            let left_associated = add::<M>(add::<M>(left, right), addend);
            let right_associated = add::<M>(left, add::<M>(right, addend));
            assert_eq!(left_associated, right_associated);

            let left_associated = mul::<M>(mul::<M>(left, right), addend);
            let right_associated = mul::<M>(left, mul::<M>(right, addend));
            assert_eq!(left_associated, right_associated);

            // Distributivity.
            let distributed = mul::<M>(left, add::<M>(right, addend));
            let expanded = add::<M>(mul::<M>(left, right), mul::<M>(left, addend));
            assert_eq!(distributed, expanded);

            // Subtraction is the inverse of addition.
            assert_eq!(sub::<M>(add::<M>(left, right), right), left);

            // An independent `i128` multiplication oracle.
            let wide_product = i128::from(left) * i128::from(right);
            let oracle_product = (wide_product % i128::from(modulus)) as i32;
            assert_eq!(mul::<M>(left, right), oracle_product);

            // The centered representative stays in range and is congruent.
            let centered = mod_pm::<M>(left);
            assert!((-half_modulus..=half_modulus).contains(&centered));
            assert_eq!(canonical::<M>(centered), left);

            assert!(is_canonical::<M>(left));
            assert!(!is_canonical::<M>(modulus));
        }
    }

    #[test]
    fn ml_kem_field_laws() {
        check_field_laws::<MlKemModulus>();
    }

    #[test]
    fn ml_dsa_field_laws() {
        check_field_laws::<MlDsaModulus>();
    }

    #[test]
    fn ml_kem_root_of_unity() {
        let modulus = MlKemModulus::MODULUS;

        assert_eq!(pow::<MlKemModulus>(17, 128), modulus - 1);
        assert_eq!(pow::<MlKemModulus>(17, 256), 1);
        assert_eq!(inv::<MlKemModulus>(2), (modulus + 1) / 2);
    }

    #[test]
    fn ml_dsa_root_of_unity() {
        let modulus = MlDsaModulus::MODULUS;

        assert_eq!(pow::<MlDsaModulus>(1753, 256), modulus - 1);
        assert_eq!(pow::<MlDsaModulus>(1753, 512), 1);
        assert_eq!(inv::<MlDsaModulus>(2), (modulus + 1) / 2);
    }

    #[test]
    fn safe_modulus_cap_is_the_i32_addition_boundary() {
        // The largest sum of two canonical coefficients for a modulus at the
        // cap still fits in i32.
        let largest_sum = 2 * (i64::from(MAX_SAFE_MODULUS) - 1);
        assert!(largest_sum <= i64::from(i32::MAX));

        // One step past the cap produces a sum that would not fit in i32.
        let just_over_cap = i64::from(MAX_SAFE_MODULUS) + 1;
        let overflowing_sum = 2 * (just_over_cap - 1);
        assert!(overflowing_sum > i64::from(i32::MAX));
    }
}
