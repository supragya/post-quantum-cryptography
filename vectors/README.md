# Test vectors

Every vector file is vendored at a pinned upstream commit and checked in
verbatim. Tests read them with `include_str!`, so a stale or edited fixture
shows up as a normal code change.

`SHA256SUMS` is the source of truth for the pinned bytes. Run
`scripts/check-vectors.sh` to verify every fixture; CI runs the same script
before the test suite.

## ML-KEM

| File | Source | Upstream commit | SHA-256 |
|---|---|---|---|
| `ml-kem/ML-KEM-512.txt` | [C2SP/CCTV `ML-KEM/intermediate/ML-KEM-512.txt`](https://github.com/C2SP/CCTV/blob/b88c4b206254ac543df240097e0f1fcc6a664821/ML-KEM/intermediate/ML-KEM-512.txt) | `b88c4b206254ac543df240097e0f1fcc6a664821` | `3cb7a5c2421d4ada68f61b9c26e6136a3436c320e0c016af7095dadb41217bf1` |

[C2SP CCTV](https://github.com/C2SP/CCTV) is the Community Cryptography Test
Vectors project, an experiment in collecting and reusing cryptography test
vectors run by the [Community Cryptography Specification Project](https://c2sp.org).
The intermediate file records a complete ML-KEM-512 key generation and
encapsulation, plus the ring and NTT intermediate values. The NTT layer checks
`s[0]` and both polynomials of the error vector against
`NTT(s[0])` and `NTT(e)`.

## ML-DSA

No ML-DSA vector files are committed yet. The first ones will be the ACVP
key-generation and signature files pinned in `docs/PLAN.md`.
