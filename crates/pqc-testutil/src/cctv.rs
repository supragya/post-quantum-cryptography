//! Parser for the [C2SP CCTV] intermediate-value text format.
//!
//! [C2SP CCTV] is the Community Cryptography Test Vectors project, an
//! experiment in collecting and reusing cryptography test vectors run by the
//! [Community Cryptography Specification Project]. The ML-KEM files record
//! every intermediate value of a key generation and encapsulation, including
//! the ring and NTT values that this crate's tests compare against.
//!
//! CCTV's intermediate files are line-oriented:
//!
//! ```text
//! d = e1e320...
//! s[0] = {1, 0, 3328, ...} = 0100...
//! NTT(s[0]) = {1837, 3137, ...} = 2d17...
//! dkPKE = NTT(s) = 2d17...
//! ```
//!
//! A line is `label = value`. The value is either a decimal array in braces or
//! a hex string. Some lines carry both: a decimal array followed by the same
//! data byte-encoded, separated by another ` = `. The parser keeps the decimal
//! array when it is present and ignores the trailing hex in that case.
//!
//! # Provenance
//!
//! The committed fixture `vectors/ml-kem/ML-KEM-512.txt` was fetched from
//! <https://github.com/C2SP/CCTV/blob/b88c4b206254ac543df240097e0f1fcc6a664821/ML-KEM/intermediate/ML-KEM-512.txt>
//! at commit `b88c4b206254ac543df240097e0f1fcc6a664821`. Its SHA-256 is
//! recorded in `vectors/SHA256SUMS` and `vectors/README.md`.
//! `scripts/check-vectors.sh` verifies the checked-in bytes against that
//! manifest, and CI runs the script before the test suite.
//!
//! This is a test-only reader. It panics with the line number when a fixture
//! does not parse, because a malformed pinned vector is a bug in the test
//! setup, not a condition the test should recover from.
//!
//! [C2SP CCTV]: https://github.com/C2SP/CCTV/tree/b88c4b206254ac543df240097e0f1fcc6a664821
//! [Community Cryptography Specification Project]: https://c2sp.org

use std::collections::BTreeMap;

/// One parsed CCTV value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CctvValue {
    /// A `{...}` decimal array.
    Decimal(Vec<i32>),
    /// A hex string decoded to bytes.
    Hex(Vec<u8>),
}

/// A parsed CCTV intermediate-value file.
#[derive(Clone, Debug, Default)]
pub struct CctvFile {
    entries: BTreeMap<String, CctvValue>,
}

impl CctvFile {
    /// Parse a CCTV intermediate-value file.
    ///
    /// # Panics
    ///
    /// Panics when a line is not `label = value`, when a decimal array is not
    /// closed, when a decimal entry is not an `i32`, or when a hex value is
    /// not valid even-length hex.
    pub fn parse(contents: &str) -> Self {
        let mut entries = BTreeMap::new();

        for (line_index, raw_line) in contents.lines().enumerate() {
            let line_number = line_index + 1;
            let line = raw_line.trim();

            if line.is_empty() {
                continue;
            }

            let (label, value) = parse_entry(line, line_number);
            entries.insert(label, value);
        }

        Self { entries }
    }

    /// Look up a decimal array.
    ///
    /// # Panics
    ///
    /// Panics when the label is missing or holds hex instead of a decimal
    /// array.
    pub fn decimal(&self, label: &str) -> &[i32] {
        match self.entries.get(label) {
            Some(CctvValue::Decimal(values)) => values,
            Some(CctvValue::Hex(_)) => {
                panic!("CCTV entry `{label}` is hex, not a decimal array")
            }
            None => panic!("CCTV entry `{label}` is missing"),
        }
    }

    /// Look up a hex value as raw bytes.
    ///
    /// # Panics
    ///
    /// Panics when the label is missing or holds a decimal array instead of
    /// hex.
    pub fn hex(&self, label: &str) -> &[u8] {
        match self.entries.get(label) {
            Some(CctvValue::Hex(bytes)) => bytes,
            Some(CctvValue::Decimal(_)) => {
                panic!("CCTV entry `{label}` is a decimal array, not hex")
            }
            None => panic!("CCTV entry `{label}` is missing"),
        }
    }
}

/// Parse one non-empty `label = value` line.
fn parse_entry(line: &str, line_number: usize) -> (String, CctvValue) {
    let (label, value_text) = split_label_and_value(line, line_number);

    let value = if value_text.starts_with('{') {
        CctvValue::Decimal(parse_decimal_array(value_text, line_number))
    } else {
        CctvValue::Hex(parse_hex_value(value_text, line_number))
    };

    (label.to_string(), value)
}

/// Split `label = value` at the first separator.
fn split_label_and_value(line: &str, line_number: usize) -> (&str, &str) {
    let Some((label, value_text)) = line.split_once(" = ") else {
        panic!("line {line_number}: expected `label = value`, got `{line}`");
    };

    (label.trim(), value_text)
}

/// Parse the `{...}` decimal array at the start of `value_text`.
fn parse_decimal_array(value_text: &str, line_number: usize) -> Vec<i32> {
    let array_text = value_text
        .strip_prefix('{')
        .expect("caller checked the opening brace");

    let Some(array_end) = array_text.find('}') else {
        panic!("line {line_number}: decimal array is not closed");
    };

    array_text[..array_end]
        .split(',')
        .map(|entry| parse_decimal_entry(entry, line_number))
        .collect()
}

/// Parse one comma-separated entry of a decimal array.
fn parse_decimal_entry(entry: &str, line_number: usize) -> i32 {
    let entry = entry.trim();

    entry
        .parse::<i32>()
        .unwrap_or_else(|error| panic!("line {line_number}: `{entry}` is not an i32: {error}"))
}

/// Parse the hex value at the end of `value_text`.
fn parse_hex_value(value_text: &str, line_number: usize) -> Vec<u8> {
    // A line can be `label = intermediate = hex`; the value is the last
    // segment.
    let hex_text = value_text.rsplit(" = ").next().unwrap_or(value_text).trim();

    hex::decode(hex_text).unwrap_or_else(|error| {
        panic!("line {line_number}: `{hex_text}` is not valid hex: {error}")
    })
}

/// Decode a `ByteEncode_12` byte string into 12-bit coefficients.
///
/// FIPS 203 stores two 12-bit coefficients in every three bytes, least
/// significant bits first:
///
/// ```text
/// coefficient[2i]     = bytes[3i] | ((bytes[3i+1] & 0x0f) << 8)
/// coefficient[2i + 1] = (bytes[3i+1] >> 4) | (bytes[3i+2] << 4)
/// ```
///
/// # Panics
///
/// Panics when the input length is not a multiple of three.
pub fn decode_byte_encode_12(bytes: &[u8]) -> Vec<i32> {
    assert_eq!(
        bytes.len() % 3,
        0,
        "ByteEncode_12 input length must be a multiple of three"
    );

    let mut coefficients = Vec::with_capacity(bytes.len() / 3 * 2);

    for chunk in bytes.chunks_exact(3) {
        let first = i32::from(chunk[0]) | ((i32::from(chunk[1]) & 0x0f) << 8);
        let second = (i32::from(chunk[1]) >> 4) | (i32::from(chunk[2]) << 4);
        coefficients.push(first);
        coefficients.push(second);
    }

    coefficients
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_decimal_and_hex_entries() {
        let file = CctvFile::parse(
            "d = e1e32068\n\
             s[0] = {1, 2, 3328} = 0102d0\n\
             dkPKE = NTT(s) = aabb\n",
        );

        assert_eq!(file.decimal("s[0]"), &[1, 2, 3328]);
        assert_eq!(file.hex("d"), &[0xe1, 0xe3, 0x20, 0x68]);
        assert_eq!(file.hex("dkPKE"), &[0xaa, 0xbb]);
    }

    #[test]
    fn decodes_two_coefficients_from_three_bytes() {
        // 0x010203 -> 0x201 | 0x030 = 513 and 48.
        assert_eq!(decode_byte_encode_12(&[1, 2, 3]), vec![513, 48]);
    }
}
