use anyhow::{Context, Result, bail};
use base64::Engine;

pub fn parse_data_url(url: &str) -> Result<(String, Vec<u8>)> {
    let (mime, data) = split_data_url(url)?;
    let bytes = decode_base64(data).context("failed to base64-decode data URL")?;
    Ok((mime.to_string(), bytes))
}

pub fn split_data_url(url: &str) -> Result<(&str, &str)> {
    let rest = url
        .trim()
        .strip_prefix("data:")
        .context("not a data URL (missing `data:` prefix)")?;
    let (meta, data) = rest
        .split_once(',')
        .context("malformed data URL (missing comma)")?;
    if !meta
        .split(';')
        .any(|part| part.trim().eq_ignore_ascii_case("base64"))
    {
        bail!("unsupported data URL: not base64-encoded");
    }
    let mime = meta.split(';').next().unwrap_or_default().trim();
    Ok((mime, data))
}

pub fn data_url(bytes: &[u8], mime: &str) -> String {
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

pub fn decode_base64(data: &str) -> Result<Vec<u8>> {
    LENIENT_BASE64
        .decode(compact_base64(data).as_bytes())
        .context("failed to base64-decode data")
}

pub fn max_base64_len(decoded_limit: usize) -> usize {
    decoded_limit.div_ceil(3) * 4
}

const LENIENT_BASE64: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::general_purpose::PAD
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

/// Stream fragments are either padded (each decodes alone) or arbitrary cuts of one encoding.
#[derive(Debug, Default)]
pub struct Base64Assembler {
    pending: Vec<u8>,
    bytes: Vec<u8>,
}

impl Base64Assembler {
    pub fn push(&mut self, fragment: &str) -> Result<()> {
        let fragment = compact_base64(fragment);
        self.pending.extend_from_slice(fragment.as_bytes());
        let decodable = if fragment.ends_with('=') && self.pending.len().is_multiple_of(4) {
            self.pending.len()
        } else {
            self.pending.len() / 4 * 4
        };
        if decodable > 0 {
            self.decode_pending(decodable)?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<u8>> {
        if !self.pending.is_empty() {
            self.decode_pending(self.pending.len())?;
        }
        Ok(self.bytes)
    }

    fn decode_pending(&mut self, len: usize) -> Result<()> {
        let decoded = LENIENT_BASE64
            .decode(&self.pending[..len])
            .context("failed to base64-decode data")?;
        self.bytes.extend_from_slice(&decoded);
        self.pending.drain(..len);
        Ok(())
    }
}

pub fn compact_base64(data: &str) -> std::borrow::Cow<'_, str> {
    let data = data.trim();
    if data.bytes().any(|b| b.is_ascii_whitespace()) {
        std::borrow::Cow::Owned(data.chars().filter(|c| !c.is_ascii_whitespace()).collect())
    } else {
        std::borrow::Cow::Borrowed(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

    #[test]
    fn data_url_round_trips_and_rejects_non_base64() {
        let url = format!("data:image/png;base64,{PNG_1X1_B64}");
        let (mime, bytes) = parse_data_url(&url).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(&bytes[1..4], b"PNG");

        for mime in ["image/png", "image/jpeg"] {
            let url = data_url(&[1, 2, 3], mime);
            assert!(url.starts_with(&format!("data:{mime};base64,")), "{mime}");
            assert_eq!(
                parse_data_url(&url).unwrap(),
                (mime.to_string(), vec![1, 2, 3]),
                "{mime}"
            );
        }

        assert_eq!(
            split_data_url(" data:audio/mp3;charset=x; BASE64,QUJD ").unwrap(),
            ("audio/mp3", "QUJD")
        );
        for (case, url) in [
            ("not a data url", "https://example.com/x.png"),
            ("not base64", "data:image/png,notbase64"),
        ] {
            assert!(parse_data_url(url).is_err(), "{case}");
        }
    }

    #[test]
    fn decode_base64_reads_raw_png_bytes() {
        let bytes = decode_base64(PNG_1X1_B64).unwrap();
        assert_eq!(&bytes[1..4], b"PNG");
        assert!(decode_base64("!!!not base64!!!").is_err());
        assert_eq!(decode_base64("QUJD\nRA==").unwrap(), b"ABCD");
        assert_eq!(decode_base64("QUJDRA").unwrap(), b"ABCD");
        assert_eq!(compact_base64(" QUJD\r\nRA== "), "QUJDRA==");
        assert!(matches!(
            compact_base64("QUJD"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn base64_assembler_handles_padded_fragments_and_arbitrary_cuts() {
        let mut a = Base64Assembler::default();
        a.push("SUQzAwAAAAAvMg==").unwrap();
        a.push("AAAA").unwrap();
        a.push("/w==").unwrap();
        assert_eq!(
            a.finish().unwrap(),
            b"ID3\x03\x00\x00\x00\x00/2\x00\x00\x00\xff"
        );

        let whole = "SUQzAwAAAAAvMg==";
        for cut in 0..whole.len() {
            let mut a = Base64Assembler::default();
            a.push(&whole[..cut]).unwrap();
            a.push(&whole[cut..]).unwrap();
            assert_eq!(
                a.finish().unwrap(),
                b"ID3\x03\x00\x00\x00\x00/2",
                "cut {cut}"
            );
        }

        let mut a = Base64Assembler::default();
        a.push(" QUJD\n").unwrap();
        a.push("RA").unwrap();
        assert_eq!(a.finish().unwrap(), b"ABCD");
        assert_eq!(Base64Assembler::default().finish().unwrap(), b"");
        assert!(Base64Assembler::default().push("!!!!").is_err());
    }
}
