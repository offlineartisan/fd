//! TTY-output sanitization to prevent terminal escape injection via filenames.

use std::fmt::{Display, Formatter};

/// True for any char that is neither printable nor permitted whitespace (only HT).
/// Covers C0/C1/DEL, bidi overrides, zero-width and format chars, and tag chars.
#[inline]
fn needs_escape(c: char) -> bool {
    if c == '\t' {
        return false;
    }
    c.is_control()
        || matches!(c,
            '\u{00AD}'                  // soft hyphen (invisible)
            | '\u{180E}'                // Mongolian vowel separator
            | '\u{200B}'..='\u{200F}'   // zero-width + LRM/RLM
            | '\u{2028}'..='\u{2029}'   // line + paragraph separators
            | '\u{202A}'..='\u{202E}'   // bidi embedding/override
            | '\u{2060}'..='\u{206F}'   // word joiner, invisibles, deprecated formats
            | '\u{FEFF}'                // BOM / zero-width no-break space
            | '\u{FFF9}'..='\u{FFFB}'   // interlinear annotation
            | '\u{E0000}'..='\u{E007F}' // language tags
        )
}

#[inline]
fn is_printable_ascii(b: u8) -> bool {
    b.wrapping_sub(0x20) < 0x5F
}

/// Return the index of the first byte in `bytes` outside printable ASCII (`0x20..=0x7E`),
/// or `bytes.len()` if all bytes are printable ASCII.
///
/// Uses a carry-free 8-byte SWAR check on little-endian `u64` words:
/// - `lo = w & 0x7F..` clears bit 7 in every lane, so adding `<= 0x80` cannot carry across bytes
///   or overflow `u64` (max lane sums: `0x7F + 0x60 = 0xDF`, `0x7F + 0x01 = 0x80`).
/// - `w & 0x80..` sets lane bit 7 iff `b >= 0x80`.
/// - `!(lo + 0x60..) & 0x80..` sets lane bit 7 iff `(b & 0x7F) < 0x20` (`0x80 - 0x20 = 0x60`).
/// - `(lo + 0x01..) & 0x80..` sets lane bit 7 iff `(b & 0x7F) == 0x7F` (`0x80 - 0x7F = 0x01`).
///
/// Because `u64::from_le_bytes` puts byte `k` in bits `8*k..8*k+8`, `bad.trailing_zeros() >> 3`
/// gives the lowest failing byte offset `0..8` on both little-endian and big-endian targets.
#[inline]
fn bad_printable_ascii_mask(w: u64) -> u64 {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    const LOW_MASK: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const LO_ADD: u64 = 0x6060_6060_6060_6060;
    const HI_ADD: u64 = 0x0101_0101_0101_0101;

    let lo = w & LOW_MASK;
    (w | !(lo + LO_ADD) | (lo + HI_ADD)) & HIGH_BITS
}

#[inline]
fn first_non_printable_ascii(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len < 8 {
        let mut i = 0;
        while i < len {
            if !is_printable_ascii(bytes[i]) {
                return i;
            }
            i += 1;
        }
        return len;
    }

    let mut i = 0;
    while i + 8 < len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let bad = bad_printable_ascii_mask(w);
        if bad != 0 {
            return i + (bad.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }

    // `i + 8 >= len`, so every byte in `(len - 8)..i` is already verified printable ASCII
    // and contributes zero bits to `bad`; any set bit lies at or after `i`.
    let tail_start = len - 8;
    let w = u64::from_le_bytes(bytes[tail_start..len].try_into().unwrap());
    let bad = bad_printable_ascii_mask(w);
    if bad != 0 {
        return tail_start + (bad.trailing_zeros() >> 3) as usize;
    }
    len
}

#[inline(never)]
fn write_sanitized_slow(
    f: &mut std::fmt::Formatter<'_>,
    raw: &str,
    mut i: usize,
) -> std::fmt::Result {
    let bytes = raw.as_bytes();
    let mut flushed = 0;

    while i < bytes.len() {
        // `i` is always at a UTF-8 char boundary: `first_non_printable_ascii` only
        // advances over single-byte ASCII (`0x20..=0x7E`), and we step by `c.len_utf8()`.
        let c = raw[i..].chars().next().unwrap();
        let next = i + c.len_utf8();
        if needs_escape(c) {
            if flushed < i {
                f.write_str(&raw[flushed..i])?;
            }
            let v = c as u32;
            if v <= 0xFF {
                write!(f, "\\x{v:02X}")?;
            } else {
                write!(f, "\\u{{{v:04X}}}")?;
            }
            flushed = next;
        }
        if next < bytes.len() && is_printable_ascii(bytes[next]) {
            i = next + first_non_printable_ascii(&bytes[next..]);
        } else {
            i = next;
        }
    }

    if flushed < bytes.len() {
        f.write_str(&raw[flushed..])?;
    }
    Ok(())
}

/// Write the sanitized contents of `raw` to `f`.
pub fn write_sanitized(f: &mut std::fmt::Formatter<'_>, raw: &str) -> std::fmt::Result {
    let bytes = raw.as_bytes();
    let first = first_non_printable_ascii(bytes);
    if first == bytes.len() {
        return f.write_str(raw);
    }
    write_sanitized_slow(f, raw, first)
}

// TODO: add something to sanitize paths directly instead of as strings.

/// A wrapper type that sanitizes the output to Display
pub(crate) struct SanitizedStr<'a> {
    raw: &'a str,
    /// If true, the content is safe to output without sanitizing,
    /// either because it is trusted, or because it isn't going to a terminal.
    is_safe: bool,
}

impl<'a> Display for SanitizedStr<'a> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if self.is_safe {
            // We don't need to sanitize anything, just forward
            self.raw.fmt(f)
        } else {
            write_sanitized(f, self.raw)
        }
    }
}

/// Sanitize for terminal output only; raw bytes pass through on pipes/files.
pub fn sanitize_for_term(raw: &str, is_terminal: bool) -> SanitizedStr<'_> {
    SanitizedStr {
        raw,
        is_safe: !is_terminal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sanitize_string(s: &str) -> String {
        SanitizedStr {
            raw: s,
            is_safe: false,
        }
        .to_string()
    }

    #[test]
    fn preserves_safe_content() {
        for s in [
            "hello.txt",
            "résumé.pdf",
            "文档.txt",
            "🦀.rs",
            "a\tb",
            "a\u{FFFD}b",
        ] {
            assert_eq!(sanitize_string(s), s);
        }
    }

    #[test]
    fn strips_osc52_clipboard_payload() {
        let attack = "innocent\x1b]52;c;cHduZWQ=\x1b\\.txt";
        let safe = sanitize_string(attack);
        assert!(!safe.contains('\x1b'));
        assert_eq!(safe, "innocent\\x1B]52;c;cHduZWQ=\\x1B\\.txt");
    }

    #[test]
    fn strips_cr_output_forgery() {
        assert_eq!(sanitize_string("A\rFAKE OUTPUT"), "A\\x0DFAKE OUTPUT");
    }

    #[test]
    fn strips_osc8_hyperlink_injection() {
        let attack = "phish\x1b]8;;https:evil.example\x1b\\phony.txt";
        assert!(!sanitize_string(attack).contains('\x1b'));
    }

    #[test]
    fn strips_del() {
        assert_eq!(sanitize_string("a\x7fb"), "a\\x7Fb");
    }

    #[test]
    fn strips_bel_and_null() {
        assert_eq!(sanitize_string("a\x07b"), "a\\x07b");
        assert_eq!(sanitize_string("a\0b"), "a\\x00b");
    }

    #[test]
    fn escape_preserves_information() {
        let s = "name\x1bX\x07Y.txt";
        assert_eq!(sanitize_string(s), "name\\x1BX\\x07Y.txt");
    }

    #[test]
    fn strips_c1_csi_and_osc_initiators() {
        // U+009B is CSI, U+009D is OSC; dangerous on 8-bit-control terminals.
        assert_eq!(sanitize_string("\u{9b}31m"), "\\x9B31m");
        assert_eq!(sanitize_string("\u{9d}0;pwned\u{9c}"), "\\x9D0;pwned\\x9C");
    }

    #[test]
    fn strips_bidi_overrides_and_zero_width() {
        // Trojan-Source style RLO/LRO that flip rendered order of filename text.
        assert_eq!(
            sanitize_string("safe\u{202E}fil\u{202D}gnp.exe"),
            "safe\\u{202E}fil\\u{202D}gnp.exe"
        );
        // Zero-width space and BOM are also format chars used to disguise filenames.
        assert_eq!(sanitize_string("a\u{200B}b"), "a\\u{200B}b");
        assert_eq!(sanitize_string("\u{FEFF}name"), "\\u{FEFF}name");
    }

    #[test]
    fn strips_unicode_line_separators() {
        assert_eq!(sanitize_string("A\u{2028}B"), "A\\u{2028}B");
        assert_eq!(sanitize_string("A\u{2029}B"), "A\\u{2029}B");
    }

    #[test]
    fn keeps_legitimate_unicode_features() {
        // Variation selectors (U+FE0F, U+E0100..) modify preceding glyphs in CJK/emoji
        // and are legitimate in filenames. Private-use chars are used by icon fonts.
        for s in [
            "heart\u{2764}\u{FE0F}.txt",
            "icon\u{E000}.cfg",
            "cjk\u{6F22}\u{E0101}.txt",
        ] {
            assert_eq!(sanitize_string(s), s);
        }
    }

    #[test]
    fn maybe_sanitize_passthrough_when_not_terminal() {
        let attack = "x\x1by";
        // Pipe context: bytes pass through unchanged (zero-copy).
        let out = sanitize_for_term(attack, false).to_string();
        assert_eq!(out, attack);
        // TTY context: escapes apply.
        assert_eq!(sanitize_for_term(attack, true).to_string(), "x\\x1By");
    }

    #[test]
    fn first_non_printable_ascii_boundaries_and_alignments() {
        let boundary_bytes: [u8; 15] = [
            0x00, 0x08, 0x09, 0x0A, 0x1F, 0x20, 0x21, 0x5A, 0x7D, 0x7E, 0x7F, 0x80, 0xBF, 0xC2,
            0xFF,
        ];

        for len in 0..=24 {
            let mut buf: Vec<u8> = (0..len).map(|i| 0x20 + (i as u8 % 0x5F)).collect();
            assert_eq!(first_non_printable_ascii(&buf), len, "clean len={len}");

            for pos in 0..len {
                let saved = buf[pos];
                for &b in &boundary_bytes {
                    buf[pos] = b;
                    let expected = if (0x20..=0x7E).contains(&b) { len } else { pos };
                    assert_eq!(
                        first_non_printable_ascii(&buf),
                        expected,
                        "len={len} pos={pos} byte={b:#04x}"
                    );
                }
                buf[pos] = saved;
            }
        }
    }

    #[test]
    fn write_sanitized_multi_segment_and_word_boundaries() {
        use std::fmt::Write as _;

        fn reference_sanitize(raw: &str) -> String {
            let mut out = String::with_capacity(raw.len());
            for c in raw.chars() {
                if needs_escape(c) {
                    let v = c as u32;
                    if v <= 0xFF {
                        write!(out, "\\x{v:02X}").unwrap();
                    } else {
                        write!(out, "\\u{{{v:04X}}}").unwrap();
                    }
                } else {
                    out.push(c);
                }
            }
            out
        }

        // Empty, short, exact word-multiple, and overlapping-tail lengths
        for len in 0..=24 {
            let clean: String = (0..len)
                .map(|i| (0x20 + (i as u8 % 0x5F)) as char)
                .collect();
            assert_eq!(sanitize_string(&clean), clean);
        }

        // Escapes at start, word boundaries, consecutive escapes, trailing escapes,
        // and clean Unicode/tab runs interleaved with escapes
        let cases = [
            "",
            "\x1b",
            "\x7f",
            "\t",
            "\x1b\x07\x7f",
            "0123456\x1b",
            "01234567\x1b",
            "012345678\x1b",
            "0123456789abcdef\x1b",
            "0123456789abcdefg\x7fhijklmno",
            "0123456789abcdef\tabcdefgh01234567",
            "文档/résumé/🦀/heart\u{2764}\u{FE0F}.txt",
            "012345678\u{202E}fil\u{202D}0123456789\x1b]52;c;abc\x1b\\文档.txt",
            "prefix_0123456789\u{00AD}mid_0123456789\u{E0000}tail_0123456789\u{E007F}",
            "trailing_escape_0123456789\r",
        ];
        for s in cases {
            assert_eq!(sanitize_string(s), reference_sanitize(s), "case={s:?}");
        }
    }

    #[test]
    fn matches_reference_for_all_unicode_scalar_values() {
        use std::fmt::Write as _;

        let mut raw = String::with_capacity(4);
        let mut actual = String::with_capacity(16);
        let mut expected = String::with_capacity(16);

        for cp in 0u32..=0x10_FFFF {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            raw.clear();
            raw.push(c);
            actual.clear();
            write!(
                actual,
                "{}",
                SanitizedStr {
                    raw: &raw,
                    is_safe: false
                }
            )
            .unwrap();

            expected.clear();
            if needs_escape(c) {
                if cp <= 0xFF {
                    write!(expected, "\\x{cp:02X}").unwrap();
                } else {
                    write!(expected, "\\u{{{cp:04X}}}").unwrap();
                }
            } else {
                expected.push(c);
            }
            assert_eq!(actual, expected, "mismatch at U+{cp:04X}");
        }
    }
}
