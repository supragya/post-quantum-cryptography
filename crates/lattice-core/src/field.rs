//! Prime-field arithmetic for the two FIPS 203/204 moduli.
//!
//! Coefficients are canonical `i32` values in `[0, q)`. Products go through
//! `i64` and are reduced eagerly with `% q`. This is the correctness-first
//! backend: it is not constant-time and it is not optimized. Montgomery or
//! Barrett reduction can replace `mul` later without changing the
//! representation or any caller.

/// A prime field used by ML-KEM or ML-DSA.
pub trait Modulus: Copy + 'static {
    /// The prime modulus.
    const Q: i32;
}

/// `q = 3329`, the ML-KEM (FIPS 203) modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KemQ;

impl Modulus for KemQ {
    const Q: i32 = 3329;
}

/// `q = 8_380_417`, the ML-DSA (FIPS 204) modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsaQ;

impl Modulus for DsaQ {
    const Q: i32 = 8_380_417;
}

/// Reduce an `i64` into `[0, q)`.
#[inline]
pub fn canonical_i64<M: Modulus>(x: i64) -> i32 {
    let q = M::Q as i64;
    let r = x % q;
    (r + ((r >> 63) & q)) as i32
}

/// Reduce an `i32` into `[0, q)`.
#[inline]
pub fn canonical<M: Modulus>(x: i32) -> i32 {
    canonical_i64::<M>(x as i64)
}

/// `a + b mod q`. Both inputs must already be canonical.
#[inline]
pub fn add<M: Modulus>(a: i32, b: i32) -> i32 {
    let q = M::Q;
    let r = a + b;
    let t = r - q;
    r - (q & !(t >> 31))
}

/// `a - b mod q`. Both inputs must already be canonical.
#[inline]
pub fn sub<M: Modulus>(a: i32, b: i32) -> i32 {
    let r = a - b;
    r + (M::Q & (r >> 31))
}

/// `-a mod q`. The input must already be canonical.
#[inline]
pub fn neg<M: Modulus>(a: i32) -> i32 {
    sub::<M>(0, a)
}

/// `a * b mod q`. Both inputs must already be canonical.
#[inline]
pub fn mul<M: Modulus>(a: i32, b: i32) -> i32 {
    canonical_i64::<M>(i64::from(a) * i64::from(b))
}

/// `base^exp mod q`.
pub fn pow<M: Modulus>(mut base: i32, mut exp: u64) -> i32 {
    let mut acc = 1;
    while exp != 0 {
        if exp & 1 == 1 {
            acc = mul::<M>(acc, base);
        }
        base = mul::<M>(base, base);
        exp >>= 1;
    }
    acc
}

/// Multiplicative inverse modulo `q`.
///
/// Returns `0` for `0`; callers that require a nonzero inverse (for example
/// zeta generation) must reject zero themselves.
#[inline]
pub fn inv<M: Modulus>(a: i32) -> i32 {
    pow::<M>(a, (M::Q - 2) as u64)
}

/// Centered representative in `[-(q - 1) / 2, (q - 1) / 2]`.
///
/// This is the `mod±` operation used by ML-DSA's norm checks. The result is
/// congruent to the input modulo `q`.
#[inline]
pub fn mod_pm<M: Modulus>(a: i32) -> i32 {
    let r = canonical::<M>(a);
    let half = (M::Q - 1) / 2;
    let t = r - half - 1;
    r - (M::Q & !(t >> 31))
}

/// Whether `a` is already in `[0, q)`.
#[inline]
pub fn is_canonical<M: Modulus>(a: i32) -> bool {
    (0..M::Q).contains(&a)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so the field tests need no RNG dependency and
    /// no `std`.
    struct XorShift(u64);

    impl XorShift {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_coeff<M: Modulus>(&mut self) -> i32 {
            (self.next_u64() % M::Q as u64) as i32
        }
    }

    fn check_laws<M: Modulus>() {
        let q = M::Q;
        let half = (q - 1) / 2;
        let edges = [0, 1, 2, q - 1, q - 2, half, half + 1];

        for &a in &edges {
            assert_eq!(canonical::<M>(a), a);
            assert_eq!(add::<M>(a, 0), a);
            assert_eq!(sub::<M>(a, a), 0);
            assert_eq!(add::<M>(a, neg::<M>(a)), 0);
            assert_eq!(mul::<M>(a, 1), a);
            assert_eq!(mul::<M>(a, 0), 0);
            assert_eq!(sub::<M>(add::<M>(a, 1), 1), a);

            if a != 0 {
                assert_eq!(mul::<M>(a, inv::<M>(a)), 1);
                assert_eq!(pow::<M>(a, (q - 1) as u64), 1);
            }
        }

        assert_eq!(canonical::<M>(q), 0);
        assert_eq!(canonical::<M>(-1), q - 1);
        assert_eq!(canonical::<M>(q + 1), 1);
        assert_eq!(canonical::<M>(-q), 0);
        assert_eq!(canonical_i64::<M>(i64::from(q) * 3), 0);

        let mut rng = XorShift::new(0x9e37_79b9_7f4a_7c15);
        for _ in 0..20_000 {
            let a = rng.next_coeff::<M>();
            let b = rng.next_coeff::<M>();
            let c = rng.next_coeff::<M>();

            assert_eq!(add::<M>(a, b), add::<M>(b, a));
            assert_eq!(mul::<M>(a, b), mul::<M>(b, a));
            assert_eq!(add::<M>(add::<M>(a, b), c), add::<M>(a, add::<M>(b, c)));
            assert_eq!(mul::<M>(mul::<M>(a, b), c), mul::<M>(a, mul::<M>(b, c)));
            assert_eq!(
                mul::<M>(a, add::<M>(b, c)),
                add::<M>(mul::<M>(a, b), mul::<M>(a, c))
            );
            assert_eq!(sub::<M>(add::<M>(a, b), b), a);

            let oracle = ((i128::from(a) * i128::from(b)) % i128::from(q)) as i32;
            assert_eq!(mul::<M>(a, b), oracle);

            let centered = mod_pm::<M>(a);
            assert!((-half..=half).contains(&centered));
            assert_eq!(canonical::<M>(centered), a);

            assert!(is_canonical::<M>(a));
            assert!(!is_canonical::<M>(q));
        }
    }

    #[test]
    fn kem_laws() {
        check_laws::<KemQ>();
    }

    #[test]
    fn dsa_laws() {
        check_laws::<DsaQ>();
    }

    #[test]
    fn kem_root_of_unity() {
        let q = KemQ::Q;
        assert_eq!(pow::<KemQ>(17, 128), q - 1);
        assert_eq!(pow::<KemQ>(17, 256), 1);
        assert_eq!(inv::<KemQ>(2), (q + 1) / 2);
    }

    #[test]
    fn dsa_root_of_unity() {
        let q = DsaQ::Q;
        assert_eq!(pow::<DsaQ>(1753, 256), q - 1);
        assert_eq!(pow::<DsaQ>(1753, 512), 1);
        assert_eq!(inv::<DsaQ>(2), (q + 1) / 2);
    }
}
