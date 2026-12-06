//! Parser for the C2SP CCTV intermediate-value text format.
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
//! This is a test-only reader. It panics with the line number when a fixture
//! does not parse, because a malformed pinned vector is a bug in the test
//! setup, not a condition the test should recover from.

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

        for (line_index, line) in contents.lines().enumerate() {
            let line_number = line_index + 1;
            let line = line.trim();

            if line.is_empty() {
                continue;
            }

            let Some((label, value_text)) = line.split_once(" = ") else {
                panic!("line {line_number}: expected `label = value`, got `{line}`");
            };

            let label = label.trim().to_string();
            let value = if let Some(array_text) = value_text.strip_prefix('{') {
                let Some(array_end) = array_text.find('}') else {
                    panic!("line {line_number}: decimal array is not closed");
                };

                let decimal_text = &array_text[..array_end];
                let values = decimal_text
                    .split(',')
                    .map(|entry| {
                        entry.trim().parse::<i32>().unwrap_or_else(|error| {
                            panic!(
                                "line {line_number}: `{}` is not an i32: {error}",
                                entry.trim()
                            )
                        })
                    })
                    .collect();

                CctvValue::Decimal(values)
            } else {
                // A line can be `label = intermediate = hex`; the value is the
                // last segment.
                let hex_text = value_text.rsplit(" = ").next().unwrap_or(value_text).trim();
                let bytes = hex::decode(hex_text).unwrap_or_else(|error| {
                    panic!("line {line_number}: `{hex_text}` is not valid hex: {error}")
                });

                CctvValue::Hex(bytes)
            };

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
