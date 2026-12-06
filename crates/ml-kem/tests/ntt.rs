use lattice_core::NttSpec;
use lattice_core::PrimeMod;
use lattice_core::field::{MlKemModulus, mul, pow};
use lattice_core::ntt::{NEVER_USED, bit_reverse, forward, inverse, pointwise_multiply};
use lattice_core::poly::{DEGREE, Poly, multiply_naive};
use ml_kem::MlKemNtt;
use pqc_testutil::{CctvFile, decode_byte_encode_12};

/// Pinned CCTV ML-KEM-512 intermediate values. See `vectors/README.md`.
const VECTOR_FILE: &str = include_str!("../../../vectors/ml-kem/ML-KEM-512.txt");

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
        (self.next_u64() % MlKemModulus::MODULUS as u64) as i32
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
    assert_eq!(MlKemNtt::ZETAS[0], NEVER_USED);

    let mut seen = vec![false; MlKemModulus::MODULUS as usize];

    for (index, &zeta) in MlKemNtt::ZETAS.iter().enumerate().skip(1) {
        let exponent = u64::from(bit_reverse(index as u32, MlKemNtt::ZETA_BITS));
        let expected = pow::<MlKemModulus>(MlKemNtt::ROOT, exponent);

        assert_eq!(
            zeta, expected,
            "entry {index} does not match the root power"
        );
        assert!(
            !seen[zeta as usize],
            "entry {index} duplicates an earlier zeta"
        );
        seen[zeta as usize] = true;
    }
}

#[test]
fn zeta_table_matches_fips_appendix_a() {
    // First 16 entries of FIPS 203 Appendix A. The appendix prints 1 at
    // index 0; this implementation stores the NEVER_USED placeholder there
    // because no butterfly reads it.
    const FIPS_APPENDIX_A: [i32; 16] = [
        1, 1729, 2580, 3289, 2642, 630, 1897, 848, 1062, 1919, 193, 797, 2786, 3260, 569, 1746,
    ];

    assert_eq!(MlKemNtt::ZETAS[0], NEVER_USED);
    assert_eq!(&MlKemNtt::ZETAS[1..16], &FIPS_APPENDIX_A[1..16]);
}

#[test]
fn inverse_scale_undoes_the_transform_length() {
    // ML-KEM's transform has 7 layers, so the inverse butterflies accumulate
    // a factor of 128.
    assert_eq!(mul::<MlKemModulus>(MlKemNtt::INVERSE_SCALE, 128), 1);
}

#[test]
fn forward_then_inverse_is_the_identity() {
    let mut random_source = XorShift::new(0x1234_5678_9abc_def0);

    for _ in 0..4 {
        let original = random_polynomial(&mut random_source);
        let mut transformed = original;

        forward::<MlKemNtt>(&mut transformed);
        inverse::<MlKemNtt>(&mut transformed);

        assert!(transformed == original);
    }
}

/// Negacyclic multiplication is multiplication in `Z_q[X] / (X^256 + 1)`.
///
/// An ordinary product of two degree-255 polynomials has degree up to 510.
/// In this ring `X^256 = -1`, so every term `c_k X^k` with `k >= 256` wraps
/// around as `c_k X^k = -c_k X^(k - 256)`. Writing the ordinary convolution
/// as `d[k] = sum_{i+j=k} a[i] b[j]`, the negacyclic result is
///
/// ```text
/// c[i] = d[i] - d[i + 256]
///      = sum_{j=0..i} a[j] b[i-j]
///        - sum_{j=i+1..255} a[j] b[256 + i - j]    (mod q).
/// ```
///
/// The minus sign on the wrapped half is the whole difference from cyclic
/// convolution. [`multiply_naive`] implements this definition directly, so
/// comparing it with `inverse(basemul(forward(a), forward(b)))` checks the
/// transform and the quadratic-factor multiplication together.
#[test]
fn basemul_matches_naive_negacyclic_multiplication() {
    let mut random_source = XorShift::new(0x0f0e_0d0c_0b0a_0908);

    for _ in 0..3 {
        let left = random_polynomial(&mut random_source);
        let right = random_polynomial(&mut random_source);

        let mut left_transformed = left;
        let mut right_transformed = right;
        forward::<MlKemNtt>(&mut left_transformed);
        forward::<MlKemNtt>(&mut right_transformed);

        let mut product = pointwise_multiply::<MlKemNtt>(&left_transformed, &right_transformed);
        inverse::<MlKemNtt>(&mut product);

        assert!(product == multiply_naive::<MlKemModulus>(&left, &right));
    }
}

#[test]
fn matches_cctv_ntt_of_s0() {
    let file = CctvFile::parse(VECTOR_FILE);
    let input = file.decimal("s[0]");
    let expected = file.decimal("NTT(s[0])");

    assert_eq!(input.len(), DEGREE);
    assert_eq!(expected.len(), DEGREE);

    let mut polynomial = Poly::ZERO;
    polynomial.coefficients.copy_from_slice(input);
    forward::<MlKemNtt>(&mut polynomial);

    assert_eq!(&polynomial.coefficients[..], expected);
}

#[test]
fn matches_cctv_ntt_of_e() {
    let file = CctvFile::parse(VECTOR_FILE);
    let input = decode_byte_encode_12(file.hex("e"));
    let expected = decode_byte_encode_12(file.hex("NTT(e)"));

    // `e` is a vector of k = 2 polynomials, and `NTT(e)` transforms each one.
    assert_eq!(input.len(), 2 * DEGREE);
    assert_eq!(expected.len(), 2 * DEGREE);

    for polynomial_index in 0..2 {
        let start = polynomial_index * DEGREE;
        let end = start + DEGREE;

        let mut polynomial = Poly::ZERO;
        polynomial.coefficients.copy_from_slice(&input[start..end]);
        forward::<MlKemNtt>(&mut polynomial);

        assert_eq!(
            &polynomial.coefficients[..],
            &expected[start..end],
            "polynomial {polynomial_index} does not match CCTV"
        );
    }
}
