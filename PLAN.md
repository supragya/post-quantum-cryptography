# ML-KEM + ML-DSA in Rust — shared-core implementation plan

Goal: implement **ML-KEM (FIPS 203)** and **ML-DSA (FIPS 204)** side by side,
sharing one lattice core: Keccak/SHAKE, field arithmetic, polynomial/vector
containers, the NTT butterfly engine, bit packing, rejection sampling, and the
test harness. The KEM and signature constructions stay separate.

The rule is: **share infrastructure and math kernels, not primitives.** A KEM
and a signature scheme have almost no high-level logic in common; forcing them
through one generic “PQC algorithm” trait would make both harder to audit.

## 0. What can actually be shared

| Component | Shared? | Notes |
|---|---|---|
| Keccak-f[1600], SHA3-256/512, SHAKE128/256 | 100% | Both standards use them; ML-KEM and ML-DSA assign different names to them |
| Bit packing / ByteEncode / BitPack | ~85% | Common writer/reader; per-scheme layouts and widths |
| `Poly`, `PolyVec`, matrix containers | ~85% | Same `N = 256`; coefficient type/range differs |
| add / sub / neg / reduce / norm | ~80% | Different moduli and centered ranges |
| NTT forward/inverse butterfly | ~80% | Same shape, different `q`, zeta count, depth, inverse factor |
| Pointwise multiplication | ~20% | ML-KEM: `basemul` over quadratic factors; ML-DSA: coefficient-wise |
| Rejection sampling | ~60% | Common XOF-reader kernel; distributions and encodings differ |
| Compression / rounding | ~20% | ML-KEM `Compress`; ML-DSA `Power2Round`, `Decompose`, hints |
| Constant-time helpers, zeroize, RNG | 100% | Shared security infrastructure |
| K-PKE / FO transform | 0% | ML-KEM only |
| Fiat–Shamir with aborts / hints | 0% | ML-DSA only |
| ACVP/CCTV test harness | ~70% | Shared JSON/hex/stream runners; per-scheme adapters |

A realistic target is one ~1.5–2k-line `lattice-core` crate, with the two
algorithm crates containing only their parameters, transforms, and encodings.

## 1. Common algebra, different NTT depth

Both schemes work in `R_q = Z_q[X]/(X^256 + 1)`, but the parameters differ
enough that the NTT must be parameterized, not copied blindly:

| Property | ML-KEM (FIPS 203) | ML-DSA (FIPS 204) |
|---|---|---|
| `q` | `3329` | `8380417` |
| primitive root | `17` | `1753` |
| root order | 256 | 512 (`1753^256 = -1`) |
| zeta count | 128 | 256 |
| zeta exponent indexing | `bitrev7(i)` | `bitrev8(i)` |
| butterfly layers | 7 (`len = 128 … 2`) | 8 (`len = 128 … 1`) |
| NTT factors | 128 quadratics `F_{q^2}` | 256 linear factors `F_q` |
| pointwise multiply | `basemul` pairs with `ZETAS[64+i]` | coefficient-wise |
| inverse factor | `128^{-1} = 3303` | `256^{-1} = 8347681` |

Critical detail: ML-KEM’s NTT intentionally stops at degree-2 factors because
`q - 1 = 3328 = 2^8 · 13` only contains `2^8`. ML-DSA’s `q - 1` contains `2^23`,
so its NTT goes one layer further and splits completely into linear factors.
A single hard-coded “8-layer NTT” will produce wrong ML-KEM vectors.

### Correctness-first NTT

Start with a clean, shared implementation:

- `ZETAS[i] = ROOT^{bitrev(i, zeta_bits)} mod q`, with `ZETAS[0]` unused.
- Forward butterfly: `t = zeta * a[j+len] mod q`, then
  `a[j+len] = a[j] - t`, `a[j] = a[j] + t`.
- Inverse butterfly: `t = a[j]`, `a[j] = t + a[j+len]`,
  `a[j+len] = (a[j+len] - t) * zeta`, then multiply by `INV_N`.
- Use `i32` coefficients and `i64` products with `% q` first. It is slower
  than Montgomery but easy to audit and exactly matches reference vectors.
- Add per-modulus Montgomery backends only after both vector suites pass; keep
  the clean implementation as the test oracle.

Proposed spec trait:

```rust
pub trait NttSpec {
    const Q: u32;
    const ROOT: u32;
    const ZETA_BITS: u32;    // 7 or 8
    const ZETA_COUNT: usize; // 128 or 256
    const LEN_MIN: usize;    // 2 for ML-KEM, 1 for ML-DSA
    const INV_N: u32;        // 128^-1 or 256^-1

    fn zetas() -> &'static [u32];
    fn pointwise_mul(a: &Poly, b: &Poly) -> Poly;
}
```

The forward/inverse drivers are shared; `pointwise_mul` is the one
algorithm-specific hook. This keeps the butterfly schedule in exactly one
place while letting ML-KEM use `basemul` and ML-DSA use coefficient-wise
multiplication.

The clean NTT was checked against the CCTV ML-KEM intermediate vectors during
planning: it matches `NTT(s[0])` and `NTT(e)` exactly. The same clean
forward/inverse pair round-trips for ML-DSA’s `q = 8380417` parameters.

## 2. Workspace layout

Use a Cargo workspace from day one. It gives the shared core a hard boundary
and prevents algorithm-specific code from leaking into it.

```text
Cargo.toml                    # [workspace]
crates/
  lattice-core/
    src/
      lib.rs
      field.rs                # Modulus trait, Fq<M>, mod±, pow, inverse
      poly.rs                 # Poly, PolyVec, matrix, add/sub/neg/reduce
      ntt.rs                  # NttSpec, forward/inverse drivers
      encode.rs               # BitReader/BitWriter, ByteEncode/BitPack
      xof.rs                  # SHA3/SHAKE streaming wrappers
      sample.rs               # rejection-sampling helpers
      ct.rs                   # constant-time compare/select
      secret.rs               # zeroizing secret buffers
      rng.rs                  # RNG trait, deterministic test RNG
  ml-kem/
    src/
      params.rs               # K = 2/3/4, eta1, du, dv, sizes
      ntt.rs                  # MlKemNtt: impl NttSpec (q=3329, 7 layers)
      poly.rs                 # basemul, compress, CBD
      kpke.rs                 # K-PKE.KeyGen/Encrypt/Decrypt
      kem.rs                  # ML-KEM.KeyGen/Encaps/Decaps
      api.rs
  ml-dsa/
    src/
      params.rs               # ML-DSA-44/65/87
      ntt.rs                  # MlDsaNtt: impl NttSpec (q=8380417, 8 layers)
      rounding.rs             # Power2Round, Decompose, HighBits/LowBits, hints
      poly.rs                 # pointwise mul, norm checks, packings
      sample.rs               # ExpandA, ExpandS, ExpandMask, SampleInBall
      keygen.rs
      sign.rs
      verify.rs
      api.rs
  pqc-testutil/
    src/
      acvp.rs                 # ACVP JSON models/helpers
      cctv.rs                 # decimal/hex/ByteEncode12 parsers
      stream.rs               # SHAKE128 deterministic accumulated runner
      assert.rs               # diff-friendly assertions
vectors/
  ml-kem/
  ml-dsa/
```

Workspace dependencies:

```toml
[workspace]
members = ["crates/lattice-core", "crates/ml-kem", "crates/ml-dsa", "crates/pqc-testutil"]
resolver = "2"

[workspace.dependencies]
sha3 = { version = "0.12", default-features = false }
subtle = { version = "2", default-features = false }
zeroize = { version = "1", default-features = false, features = ["derive"] }
hex = "0.4"                 # test-only
serde = { version = "1", features = ["derive"] }  # test-only
serde_json = "1"            # test-only
proptest = "1"              # test-only
criterion = "0.5"           # bench-only
```

### 2.1 `no_std` is a C0 constraint, not a later cleanup

All three library crates (`lattice-core`, `ml-kem`, `ml-dsa`) should start with
`#![no_std]`. The algorithms need no heap: every key, ciphertext, signature,
polynomial, and matrix has a fixed maximum size. Retrofitting `no_std` after
using `Vec`, `String`, `std::io`, or `std::error::Error` is much more work.

Feature policy:

```toml
[features]
default = ["std"]
std = ["alloc"]          # std::error::Error, OsRng, test conveniences
alloc = []               # optional Vec/String APIs; core algorithms do not need it
os-rng = ["dep:getrandom"]
```

Rules:

- Core code uses `core`, fixed-size arrays, and caller-provided `&mut [u8]`
  output buffers. No `Vec`, `String`, `HashMap`, or `std::io`.
- `alloc` is optional and only for convenience APIs; the KEM/signature paths
  must work with `--no-default-features`.
- RNG is injected: `keygen(&mut rng)`, `encaps(&mut rng, ...)`,
  `sign(&mut rng, ...)`. `OsRng`/`getrandom` lives behind `std` or `os-rng`.
- Errors are a local enum implementing `core::fmt::Display`; implement
  `std::error::Error` only under `std`.
- `zeroize` and `subtle` are used with `default-features = false`.
- `sha3` is used with `default-features = false`; its `alloc`/`oid` defaults
  are not needed.
- `serde`, `serde_json`, `hex`, `proptest`, and `criterion` are test/bench-only
  and never appear in the library dependency graph.
- Unit tests inside a `no_std` crate need `#[cfg(test)] extern crate std;` or
  should live in integration tests, which use the std test harness.
- CI must include `cargo check --no-default-features` and a bare-metal target
  check (for example `thumbv7em-none-eabi`) to catch accidental `std` use.
- `no_std` does not mean “no panic”: embedded binaries still need a panic
  handler. Library code should return errors for malformed inputs rather than
  panicking.

Const-generic sizing caveat: key sizes depend on `K`/`L`, and stable Rust has
limits on array lengths derived from associated consts. Prefer caller-provided
slices or concrete per-parameter types generated by a small macro; do not pull
in `alloc` just to size a key buffer.

## 3. Shared core details

### 3.1 Field layer

```rust
pub trait Modulus: Copy + 'static {
    const Q: u32;
    const Q64: u64;
}

pub struct Fq<M: Modulus>(u32);

pub trait FieldOps<M: Modulus> {
    fn add(a: u32, b: u32) -> u32;
    fn sub(a: u32, b: u32) -> u32;
    fn mul(a: u32, b: u32) -> u32;
    fn pow(a: u32, e: u64) -> u32;
    fn inv(a: u32) -> u32;        // a^(q-2)
    fn mod_pm(a: i64) -> i32;     // centered representative
}
```

- Use `u64` intermediates and `% q` first.
- ML-KEM coefficients are usually treated as `[0, q)`.
- ML-DSA needs centered representatives and `mod±` constantly; do not force
  every polynomial into `u16`.
- Add Montgomery/Barrett implementations per modulus later, behind the same
  interface, and test them against the clean one.
- Group/field tests: closure, associativity, distributivity, identity,
  inverse, `x^q = x`, `x^(q-1) = 1`, and primitive-root order.

### 3.2 Polynomial layer

```rust
pub struct Poly {
    pub c: [i32; 256],
}

pub struct PolyVec<const K: usize> {
    pub v: [Poly; K],
}
```

Use `i32` coefficients for both schemes initially. ML-KEM could use `i16`, but
the memory/performance win is not worth the duplicated code during bring-up.
Later, add an `i16` ML-KEM specialization behind the same API if benchmarks
justify it.

Shared operations: `add`, `sub`, `neg`, `reduce`, `copy`, `infinity_norm`,
`center`, `is_zero`, `serialize`/`deserialize` hooks. ML-DSA’s `PolyVec` uses
different `K`/`L` dimensions, but the container is generic.

### 3.3 Encoding / bit packing

A shared `BitWriter` / `BitReader` with arbitrary width covers:

- ML-KEM `ByteEncode_d` / `ByteDecode_d` for `d = 1, 4, 5, 10, 11, 12`.
- ML-DSA `SimpleBitPack` / `BitPack` for `t1`, `t0`, `z`, `w1`, `eta`, and
  signature fields.
- ML-DSA `HintBitPack` is special (sparse indices + padding) and stays in
  `ml-dsa`.

Keep the bit order explicit (little-endian bit order) and test every width
with round-trip and boundary vectors.

### 3.4 XOF layer

Expose primitives, not algorithm names:

```rust
pub fn sha3_256(input: &[u8]) -> [u8; 32];
pub fn sha3_512(input: &[u8]) -> [u8; 64];
pub fn shake128_reader(seed: &[u8]) -> Shake128Reader;
pub fn shake256_reader(seed: &[u8]) -> Shake256Reader;
```

Naming trap: **FIPS 203 and FIPS 204 reuse `H` and `G` with different
meanings.**

| Name | ML-KEM | ML-DSA |
|---|---|---|
| `H` | SHA3-256 | SHAKE256 |
| `G` | SHA3-512 | SHAKE128 |
| `J` | SHAKE256(·, 32) | not used |
| XOF for matrix | SHAKE128 | SHAKE128 (`G`) |

Never put `H`/`G` in the shared API. Define algorithm-local aliases in
`ml-kem`/`ml-dsa` only.

### 3.5 Sampling

Share:

- A streaming `XofReader` abstraction.
- A generic rejection loop that reads fixed-width values and accepts values
  below a bound.
- Bit-unpacking into centered coefficient ranges.

Keep algorithm-specific:

- ML-KEM `SampleNTT` (12-bit pairs, accept `< 3329`) and `SamplePolyCBD_η`.
- ML-DSA `RejNTTPoly` (3-byte, 23-bit values, accept `< 8380417`),
  `RejBoundedPoly` (half-byte mapping), `ExpandMask`, and `SampleInBall`.

Do not assume fixed XOF block sizes. ML-KEM’s `unlucky/` vectors require more
than 575 bytes from SHAKE128; ML-DSA’s `ExpandA` rejection also varies.

### 3.6 Security helpers

- `ct_eq`, `ct_select`, `ct_cmov`, `ct_lt`, `ct_abs`.
- `Secret<T>` wrappers with `zeroize` on drop.
- RNG trait with deterministic test implementation.
- No `Debug` on secret-bearing types.
- `#![forbid(unsafe_code)]` in all crates initially.

## 4. ML-KEM-specific work

Parameters:

| Set | k | η1 | η2 | du | dv | ek | dk | ct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ML-KEM-512 | 2 | 3 | 2 | 10 | 4 | 800 | 1632 | 768 |
| ML-KEM-768 | 3 | 2 | 2 | 10 | 4 | 1184 | 2400 | 1088 |
| ML-KEM-1024 | 4 | 2 | 2 | 11 | 5 | 1568 | 3168 | 1568 |

Implement:

- `NttSpec` impl with `q = 3329`, `ROOT = 17`, `ZETA_BITS = 7`,
  `ZETA_COUNT = 128`, `LEN_MIN = 2`, `INV_N = 3303`.
- `basemul` over pairs using `ZETAS[64+i]` and `-ZETAS[64+i]`.
- `Compress_d` / `Decompress_d` and `from_msg` / `to_msg`.
- `SampleNTT`, `SamplePolyCBD_η`, matrix generation with
  `A[i][j] = SampleNTT(ρ || j || i)`.
- K-PKE Algorithms 12–14.
- ML-KEM Algorithms 16–18: `G(d || k)` domain separation, `H(ek)`,
  `G(m || H(ek))`, implicit rejection `J(z || c)`, constant-time ciphertext
  comparison.
- Input validation: modulus check and decapsulation-key hash check.

ML-KEM tests: CCTV intermediate values, ACVP keyGen/encapDecap, modulus/
unlucky/strcmp negatives, accumulated hashes.

## 5. ML-DSA-specific work

Parameters (FIPS 204):

| Set | k | l | η | τ | β | γ1 | γ2 | ω | pk | sk | sig |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| ML-DSA-44 | 4 | 4 | 2 | 39 | 78 | `2^17` | `(q-1)/88` | 80 | 1312 | 2560 | 2420 |
| ML-DSA-65 | 6 | 5 | 4 | 49 | 196 | `2^19` | `(q-1)/32` | 55 | 1952 | 4032 | 3309 |
| ML-DSA-87 | 8 | 7 | 2 | 60 | 120 | `2^19` | `(q-1)/32` | 75 | 2592 | 4896 | 4627 |

Common constants: `q = 8380417`, `N = 256`, `D = 13`, `ROOT = 1753`,
`ZETA_BITS = 8`, `ZETA_COUNT = 256`, `LEN_MIN = 1`, `INV_N = 8347681`.

Implement:

- `NttSpec` impl with 8 layers and coefficient-wise pointwise multiplication.
- `Power2Round`, `Decompose`, `HighBits`, `LowBits`, `MakeHint`, `UseHint`,
  `mod±`, and infinity-norm checks.
- `ExpandA` (SHAKE128), `ExpandS` (SHAKE256), `ExpandMask` (SHAKE256),
  `SampleInBall` (SHAKE256).
- KeyGen: `(ρ, ρ′, K) = H(seed || k || l, 128)`, `Â = ExpandA(ρ)`,
  `(s1, s2) = ExpandS(ρ′)`, `t = A·s1 + s2`, `(t1, t0) = Power2Round(t)`,
  `tr = H(pk, 64)`.
- Sign: `μ = H(tr || M′, 64)`, `ρ″ = H(K || rnd || μ, 64)`,
  `y = ExpandMask(ρ″, κ)`, `w = A·y`, `w1 = HighBits(w)`,
  `c̃ = H(μ || w1Encode(w1), λ/4)`, `c = SampleInBall(c̃)`,
  `z = y + c·s1`, `r0 = LowBits(w - c·s2)`, hints, then the rejection loop.
- Verify: decode, `c = SampleInBall(c̃)`, `w′ = A·z - c·t1·2^D`,
  `w1′ = UseHint(h, w′)`, check `‖z‖∞ < γ1 - β` and
  `H(μ || w1Encode(w1′)) == c̃`.
- Support both **hedged** (default, 32-byte `rnd`) and **deterministic**
  (`rnd = 0`) signing.
- Support context strings and the pure/pre-hash interface variants. Keep the
  pre-hash wrapper separate from the core `Sign_internal`.
- Optional seed-only private-key format and expanded-key format; ACVP `tr1`
  tests both, but baseline `FIPS204` first.

ML-DSA tests: ACVP keyGen/sigGen/sigVer, CCTV accumulated hashes and field
operation vector, CCTV benchmark messages (timing + sign/verify sanity),
round-trip and tamper tests.

## 6. Milestones

### C0 — Workspace bootstrap (1 day)

- Create workspace and four crates.
- Put `#![no_std]` in `lattice-core`, `ml-kem`, and `ml-dsa` from the first
  commit; add the `std`/`alloc` feature skeleton.
- CI: `fmt`, `clippy -D warnings`, `test`, `test --release`, `doc`,
  `check --no-default-features`, and a bare-metal target check.
- `vectors/README.md` with provenance and pinned commits.
- `pqc-testutil` skeleton: hex, JSON, diff assertions.

Exit: empty suites pass in CI, including the `no_std` build.

### C1 — Shared field layer (2 days)

- `Modulus`/`Fq` for `q = 3329` and `q = 8380417`.
- `mod±`, `pow`, `inv`, canonicalization.
- Group/field law tests for both moduli.
- Zeta generation and order checks:
  - ML-KEM: `17^128 = -1`, `17^256 = 1`, 128 distinct zetas.
  - ML-DSA: `1753^256 = -1`, `1753^512 = 1`, 256 distinct zetas.
- Python/Sage oracle fixture for powers and inverses.

Exit: both fields pass full-domain/property tests.

### C2 — Shared polynomial + NTT (3–4 days)

- `Poly`, `PolyVec`, add/sub/neg/reduce.
- Shared forward/inverse NTT driver with `NttSpec`.
- ML-KEM `basemul`; ML-DSA coefficient-wise multiply.
- Naive negacyclic convolution reference for both.
- `invntt(ntt(a)) == a` for both parameter sets.
- ML-KEM: exact match against CCTV `NTT(s[0])`, `NTT(e)`.
- ML-DSA: NTT round-trip + `invntt(pointwise(ntt(a), ntt(b))) == naive(a,b)`.

Exit: shared NTT engine is green for both moduli.

### C3 — Shared encoding/XOF/sampling (3 days)

- `BitReader`/`BitWriter`, ByteEncode/Decode, SimpleBitPack.
- SHA3/SHAKE wrappers and NIST SHA-3 test vectors.
- Rejection-sampling helpers.
- ML-KEM: `SampleNTT`, CBD; check CCTV matrix and `s`/`e` vectors.
- ML-DSA: `ExpandA`, `ExpandS`, `ExpandMask`, `SampleInBall`; check ACVP
  keyGen and CCTV field-operation vectors.

Exit: both schemes can generate all sampled objects from fixed seeds.

### K1 — ML-KEM K-PKE (2–3 days)

- K-PKE KeyGen/Encrypt/Decrypt.
- `Compress`/`Decompress`, `from_msg`/`to_msg`.
- CCTV intermediate `t`, `ek`, `c`, `u`, `v`, `w`, `μ`.
- ACVP keyGen and encapsulation vectors.

Exit: K-PKE matches all FIPS 203 vectors.

### K2 — ML-KEM KEM (2 days)

- KeyGen/Encaps/Decaps, implicit rejection, validation.
- Full ACVP, CCTV negative/strcmp, accumulated 10k.
- Constant-time Decaps review.

Exit: ML-KEM-512/768/1024 complete and green.

### D1 — ML-DSA rounding/hints (3 days)

- `Power2Round`, `Decompose`, `HighBits`, `LowBits`, `MakeHint`, `UseHint`.
- `mod±`, centered norms, `t1`/`t0`/`w1`/`z` packings.
- CCTV ML-DSA field-operation vector hash (`f9306634…`) and
  `ML-DSA/accumulated` 100/10k runs.

Exit: rounding and hint logic match the exhaustive field vector.

### D2 — ML-DSA keygen/sign/verify (4–5 days)

- KeyGen, Sign (hedged + deterministic), Verify, context and pre-hash.
- ACVP keyGen/sigGen/sigVer.
- CCTV accumulated 10k/60M hashes; benchmark messages for timing.
- Rejection-loop correctness and norm-bound tests.

Exit: ML-DSA-44/65/87 complete and green.

### H — Hardening (ongoing)

- Constant-time ML-KEM Decaps; careful review of ML-DSA secret-dependent
  branches and rejection loop.
- Zeroize secrets; fuzz decoders/parsers; Miri; benchmarks.
- Keep the `no_std` build green throughout; add optional `alloc` convenience
  APIs, seed-only key formats, and serialization features later.

## 7. Test-vector sources (pin everything)

| Source | ML-KEM | ML-DSA |
|---|---|---|
| [NIST ACVP-Server](https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files) | `ML-KEM-keyGen-FIPS203/`, `ML-KEM-encapDecap-FIPS203/` | `ML-DSA-keyGen-FIPS204/`, `ML-DSA-sigGen-FIPS204/`, `ML-DSA-sigVer-FIPS204/`; `tr1` later |
| [C2SP CCTV](https://github.com/C2SP/CCTV/tree/main) | `ML-KEM/intermediate/`, `modulus/`, `unlucky/`, `strcmp/`, accumulated | `ML-DSA/accumulated/`, `ML-DSA/benchmark/` |
| [pq-crystals/kyber, `standard`](https://github.com/pq-crystals/kyber/tree/standard) | `ref/ntt.c`, `ref/test/test_vectors.c` | — |
| [pq-crystals/dilithium](https://github.com/pq-crystals/dilithium) | — | `ref/ntt.c`, `ref/test/test_vectors.c` |
| [post-quantum-cryptography/KAT](https://github.com/post-quantum-cryptography/KAT) | `MLKEM/` | `MLDSA/` |
| RustCrypto `ml-kem`, `ml-dsa` (dev-only) | differential tests | differential tests |
| Local Python/Sage oracle | field/ring/NTT fixtures | field/rounding/NTT fixtures |

Pinned snapshots used while writing this plan:

- CCTV `main` @ `b88c4b206254ac543df240097e0f1fcc6a664821`
  (2026-11-01).
  `ML-KEM/intermediate/ML-KEM-512.txt` SHA-256
  `3cb7a5c2421d4ada68f61b9c26e6136a3436c320e0c016af7095dadb41217bf1`.
- ACVP-Server `master` @ `c719d09ba78c58c8a2083f0967c23fafb2e088bc`
  (RELEASE/v1.1.0.44, 2026-12-01).
  `ML-KEM-keyGen-FIPS203/internalProjection.json` SHA-256
  `1708c2d54d17a53577cd56694c002ef7a6687baaf05d567a077fee770a56d713`.
- pq-crystals/kyber `standard` @
  `d5b791c0c601b543233daccbae2845c6197a9e77` (2024-08-21).
  `ref/ntt.c` SHA-256
  `aeeee3cf363ce87b0617693cee82bed181f1bda5ad90cd355e97a5306bbf65d1`.
- pq-crystals/dilithium `master` @
  `d35ba3fe5449bee3e6d43e1f296c3ca818bd36be` (2026-06-03).
- post-quantum-cryptography/KAT `main` @
  `f238e347b1323344208eb316df9993c923334817` (2025-04-05).

CCTV ML-DSA accumulated vectors:

| Set | 100 | 10 000 | 60 000 000 |
|---|---|---|---|
| ML-DSA-44 | `d51148e1…` | `e7fd21f6…` | `080b4804…` |
| ML-DSA-65 | `8358a184…` | `5ff5e196…` | `0af0165d…` |
| ML-DSA-87 | `8c3ad714…` | `80a8cf39…` | `011166e9…` |

CCTV ML-DSA field-operation vector SHA-256:
`f930663417278156ab05d940294a77210a809c924d8ab63ec72f4526247602c7`.

Concrete fetches:

```sh
# ML-KEM NTT/ring vectors
curl -fL -o vectors/ml-kem/ML-KEM-512.txt \
  https://raw.githubusercontent.com/C2SP/CCTV/b88c4b206254ac543df240097e0f1fcc6a664821/ML-KEM/intermediate/ML-KEM-512.txt

# ML-KEM ACVP
curl -fL -o vectors/ml-kem/acvp-keygen.json \
  https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-KEM-keyGen-FIPS203/internalProjection.json

# ML-DSA ACVP
curl -fL -o vectors/ml-dsa/acvp-keygen.json \
  https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-keyGen-FIPS204/internalProjection.json
curl -fL -o vectors/ml-dsa/acvp-siggen.json \
  https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files/ML-DSA-sigGen-FIPS204/internalProjection.json

# ML-DSA accumulated/benchmark
curl -fL -o vectors/ml-dsa/accumulated-README.md \
  https://raw.githubusercontent.com/C2SP/CCTV/b88c4b206254ac543df240097e0f1fcc6a664821/ML-DSA/accumulated/README.md
```

## 8. Test harness design

`pqc-testutil` should expose:

- `hex`, `parse_decimal_array`, `ByteEncode12` parsers.
- `AcvpKeyGen`, `AcvpEncapDecap`, `AcvpSigGen`, `AcvpSigVer` structs.
- A `KatRunner` trait with `run_keygen`, `run_encap`, `run_sign`, `run_verify`.
- A deterministic SHAKE128 stream reader for pq-crystals accumulated tests.
- Diff-friendly assertion helpers (`assert_eq_hex`, `assert_poly_eq`) that
  show the first mismatching index and both values.

Per-scheme adapters should be thin: parse the ACVP JSON, call the deterministic
API, compare bytes. Do not make the shared harness aware of KEM vs signature
semantics beyond the four operations.

CI cadence:

| Layer | Run | Content |
|---|---|---|
| PR | every commit | unit/property, CCTV intermediate, ACVP subset |
| PR | every commit | `cargo test --release` for arithmetic bounds |
| Nightly | nightly | full ACVP ML-KEM + ML-DSA, CCTV 10k accumulated |
| Weekly | weekly | 1M/60M accumulated, fuzz, Miri, differential |
| Release | manual | full vectors, benches, docs |

## 9. Risk register (now with both schemes)

| Risk | Mitigation |
|---|---|
| Sharing so aggressively that one algorithm’s assumptions leak into the other | Shared core has no KEM/signature logic; algorithm crates own their transforms |
| Assuming ML-KEM and ML-DSA NTTs are identical | Parameterize `LEN_MIN`, zeta count, `INV_N`, pointwise multiply; test each separately |
| `H`/`G` naming collision between FIPS 203 and FIPS 204 | Shared API exposes `sha3_256`, `sha3_512`, `shake128`, `shake256`; aliases live per crate |
| Mixing Montgomery and standard domains | Clean `% q` implementation first; keep it as oracle; document domain per backend |
| `A` index order (`i||j` vs `j||i`) | Final FIPS 203 uses `A[i][j] = SampleNTT(ρ || j || i)`; ACVP catches it |
| ML-KEM `i16` vs ML-DSA `i32` ranges | Shared `i32` `Poly` initially; specialize ML-KEM later if needed |
| ML-DSA rejection loop is variable-time | It is inherent to the scheme; do not claim constant-time signing. Review secret-dependent branches and document leakage |
| ML-KEM Decaps must be constant-time | `ct_eq`/`ct_select`, no early return, implicit rejection |
| ACVP revision drift (`FIPS203-tr1`, `FIPS204-tr1`) | Pin baseline revisions and commit SHAs; add `tr1` behind a feature/flag later |
| Kyber round-3 / Dilithium round-3 KATs mistaken for final standards | Use ACVP final and CCTV final vectors; round-3 vectors differ |
| Over-generalization slows optimization | Keep `NttSpec`/`Modulus` narrow; allow per-algorithm specialized backends behind the trait |
| Accidental `std`/`alloc` dependency in core | `#![no_std]` from C0; CI `check --no-default-features` + bare-metal target; test-only deps isolated |
| Const-generic key sizes fight stable Rust | Caller-provided slices or concrete per-parameter types; no `Vec` in core |
| Secret leakage in errors/logs | No `Debug` on secret types; `zeroize`; structured errors without key material |

## 10. Definition of done for the shared phase

- One `lattice-core` NTT engine runs both `q = 3329` and `q = 8380417`.
- Field/group laws pass for both moduli.
- ML-KEM `ntt(s[0])` and `ntt(e)` match CCTV exactly.
- ML-DSA NTT round-trips and pointwise multiplication matches naive
  convolution.
- Both schemes’ bit packing round-trips at every width.
- SHAKE/SHA3 wrappers pass NIST vectors.
- `pqc-testutil` can parse both ACVP schemas and run deterministic cases.
- `cargo check --no-default-features` and a bare-metal target build pass for
  all three library crates.
- No `unsafe`, no duplicated butterfly/NTT code, and no shared `H`/`G`
  aliases.
