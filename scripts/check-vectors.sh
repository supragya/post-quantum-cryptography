#!/usr/bin/env bash
#
# Verify every vendored test vector against vectors/SHA256SUMS.
#
# The manifest is the source of truth for the pinned bytes. Update it only
# together with the fixture and the provenance notes in vectors/README.md.

set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repository_root"

if command -v sha256sum >/dev/null 2>&1; then
    sha256sum --check vectors/SHA256SUMS
elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 --check vectors/SHA256SUMS
else
    echo "error: need sha256sum or shasum to verify test vectors" >&2
    exit 1
fi
