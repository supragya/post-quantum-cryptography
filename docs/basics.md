# Basics of PQC

## Construction of matrix `A`
- Depends on `polynomial rings` denoted by `R_q` where `q` is some prime modulus.
    - `R_q = Z[q] / (X^n + 1)`; n = 256 = 2^8; same for both ML-KEM and ML-DSA
- We define some matrix `A` of size `(k, l)` which contains the elements from the polynomial ring `R_q`.

## Key establishment: FIPS 203 - ML-KEM (Module Lattice based - Key Encapsulation Mechanism)
- Security Model: IND-CCA2 
    - Indistinguishability under Adaptive Chosen Cyphertext Attack 2
- Parameter sets:
    - `q = 3329 = 2^8 x 13 + 1`
        - `zeta = 17` (256th root of 1 under q = 3329)
    - Only deals with square matrices of `A`, so `k = l` below
        - ML-KEM-1024 (2^8 x 4), k = 4 (highest security, worst perf)
        - ML-KEM-768  (2^8 x 3), k = 3 (medium security, medium perf)
        - ML-KEM-512  (2^8 x 2), k = 2 (worst security, highest perf)

## Digital Signatures: FIPS 204 - ML-DSA (Module Lattice based - Digital Signatures Algorithm)
- Security Model: SUF-CMA
    - Strong existential unforgeability under Chosen Message Attack
- Parameter sets:
    - `q = 8,380,417 = 2^23 - 2^13 + 1`
        - `zeta = 1,753` (512th root of 1 under q = 8,380,417)
    - ML-DSA-87 (k=8, l=7) (highest security, worst perf)
    - ML-DSA-65 (k=6, l=5) (medium security, medium perf)
    - ML-DSA-44 (k=4, l=4) (worst security, highest perf)