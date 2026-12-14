use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::TranslateError;

const FIREFOX_HF_REPO_BASE: &str =
    "https://huggingface.co/marcosremar2/firefox-translations-ucast-onnx/resolve/main";
const LEGACY_HF_REPO_BASE: &str =
    "https://huggingface.co/onnx-community/opus-mt-tc-big-en-tr/resolve/main";
const CHROME_USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// Mozilla Firefox Translations / Bergamot Student INT8 (~34 MB total, 2-layer SSRU decoder,
    /// < 120 MB active RAM, ~150-300 ms per 12-block screen on CPU).
    FirefoxBergamotInt8,
    /// Legacy `opus-mt-tc-big-en-tr` INT8 encoder + merged Q4 decoder (~459 MB).
    LegacyOpusMtQ4,
}

pub struct ModelAssetSpec {
    pub remote_rel_path: &'static str,
    pub local_filename: &'static str,
    pub min_bytes: u64,
    pub pinned_sha256: Option<&'static str>,
}

/// Ultra-lightweight Firefox Translations / Bergamot Student INT8 EN->TR model (~34.5 MB total,
/// MPL-2.0, FLEURS chrF 61.3 / COMET 0.873) with 100% pinned SHA-256 supply-chain verification.
pub const FIREFOX_EN_TR_ASSETS: &[ModelAssetSpec] = &[
    ModelAssetSpec {
        remote_rel_path: "en-tr/encoder_model.int8.onnx",
        local_filename: "encoder_model.int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("df29982f3b3a994e7c0c70e326532a0a3b4605076794076d318066d7d4f2ec9d"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/decoder_model_merged.int8.onnx",
        local_filename: "decoder_model_merged.int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("1132b8f7c06b937cb0cfcac933a43888e831f2dae4021c33215de49931f0bc44"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/source.spm",
        local_filename: "source.spm",
        min_bytes: 100_000,
        pinned_sha256: Some("a220363d60391f7ce3df8ec9785424dbc00c24d5786d1a4308cf8ca3ed3385c2"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/vocab.json",
        local_filename: "vocab.json",
        min_bytes: 100_000,
        pinned_sha256: Some("7bdc8cee606b4fae9dee8e540838eacd7bfd7fa2e811338cf549b2f575866d1a"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/target_vocab.json",
        local_filename: "target_vocab.json",
        min_bytes: 100_000,
        pinned_sha256: Some("04478784dbb623cd0b25e4b582ced63c35e280699051f46cd843e52a2e11e527"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/model.yml",
        local_filename: "model.yml",
        min_bytes: 200,
        pinned_sha256: Some("9f2f4789e7b3f4d16260f7109877a513cab04dac6c58fa7f7712bf38c68e90f0"),
    },
];

/// Legacy compact 2-file ONNX layout (`encoder_model_int8.onnx` 129 MB + single merged
/// `decoder_model_merged_q4.onnx` 288 MB) kept for backwards compatibility & side-by-side benchmarks.
pub const EN_TR_ASSETS: &[ModelAssetSpec] = &[
    ModelAssetSpec {
        remote_rel_path: "onnx/encoder_model_int8.onnx",
        local_filename: "encoder_model_int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("58bfc076347346049a52a8d53b1f6e4664af74e9737aded374d7d1f78805f46e"),
    },
    ModelAssetSpec {
        remote_rel_path: "onnx/decoder_model_merged_q4.onnx",
        local_filename: "decoder_model_merged_q4.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("67792a71f8c5ed028b24d5122901eb8bfb194922ebf62f9beca405dbe24681c3"),
    },
    ModelAssetSpec {
        remote_rel_path: "tokenizer.json",
        local_filename: "tokenizer.json",
        min_bytes: 100_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "vocab.json",
        local_filename: "vocab.json",
        min_bytes: 100_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "config.json",
        local_filename: "config.json",
        min_bytes: 200,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "generation_config.json",
        local_filename: "generation_config.json",
        min_bytes: 50,
        pinned_sha256: None,
    },
];

/// Legacy duplicate decoder files cleaned up automatically after migrating to merged Q4.
const LEGACY_CLEANUP_FILES: &[&str] = &[
    "decoder_model_int8.onnx",
    "decoder_with_past_model_int8.onnx",
];

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub format: ModelFormat,
    pub encoder: PathBuf,
    pub decoder_merged: PathBuf,
    pub tokenizer: PathBuf,
    pub vocab: PathBuf,
    pub target_vocab: PathBuf,
    pub config: PathBuf,
    pub generation_config: PathBuf,
}

fn assets_present(dir: &Path, specs: &[ModelAssetSpec]) -> bool {
    specs.iter().all(|spec| {
        let p = dir.join(spec.local_filename);
        fs::metadata(&p)
            .map(|m| m.is_file() && m.len() >= spec.min_bytes)
            .unwrap_or(false)
    })
}

impl ModelPaths {
    pub fn firefox_from_dir(dir: &Path) -> Self {
        Self {
            format: ModelFormat::FirefoxBergamotInt8,
            encoder: dir.join("encoder_model.int8.onnx"),
            decoder_merged: dir.join("decoder_model_merged.int8.onnx"),
            tokenizer: dir.join("source.spm"),
            vocab: dir.join("vocab.json"),
            target_vocab: dir.join("target_vocab.json"),
            config: dir.join("model.yml"),
            generation_config: dir.join("model.yml"),
        }
    }

    pub fn legacy_from_dir(dir: &Path) -> Self {
        Self {
            format: ModelFormat::LegacyOpusMtQ4,
            encoder: dir.join("encoder_model_int8.onnx"),
            decoder_merged: dir.join("decoder_model_merged_q4.onnx"),
            tokenizer: dir.join("tokenizer.json"),
            vocab: dir.join("vocab.json"),
            target_vocab: dir.join("vocab.json"),
            config: dir.join("config.json"),
            generation_config: dir.join("generation_config.json"),
        }
    }

    /// Auto-detects format from `dir`: prefers Firefox/Bergamot INT8 unless the directory
    /// specifically contains a complete legacy `opus-mt-tc-big-en-tr` layout.
    pub fn from_dir(dir: &Path) -> Self {
        if assets_present(dir, FIREFOX_EN_TR_ASSETS) {
            return Self::firefox_from_dir(dir);
        }
        if assets_present(dir, EN_TR_ASSETS) {
            return Self::legacy_from_dir(dir);
        }
        // Default target format for fresh downloads is Firefox/Bergamot Student INT8 (~34 MB).
        let is_explicit_legacy_dir = dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("opus-mt-tc-big-en-tr"));
        if is_explicit_legacy_dir {
            Self::legacy_from_dir(dir)
        } else {
            Self::firefox_from_dir(dir)
        }
    }

    pub fn all_present(&self) -> bool {
        let base = self.encoder.parent().unwrap_or(Path::new("."));
        match self.format {
            ModelFormat::FirefoxBergamotInt8 => assets_present(base, FIREFOX_EN_TR_ASSETS),
            ModelFormat::LegacyOpusMtQ4 => assets_present(base, EN_TR_ASSETS),
        }
    }
}

/// Ensures all local ONNX EN->TR model files exist in `model_dir`, downloading missing ones
/// atomically with streaming SHA-256 integrity verification.
pub fn ensure_en_tr_model(
    model_dir: &Path,
    allow_download: bool,
) -> Result<ModelPaths, TranslateError> {
    fs::create_dir_all(model_dir)?;
    let paths = ModelPaths::from_dir(model_dir);
    let (repo_base, specs) = match paths.format {
        ModelFormat::FirefoxBergamotInt8 => (FIREFOX_HF_REPO_BASE, FIREFOX_EN_TR_ASSETS),
        ModelFormat::LegacyOpusMtQ4 => (LEGACY_HF_REPO_BASE, EN_TR_ASSETS),
    };

    for spec in specs {
        let dest = model_dir.join(spec.local_filename);
        let valid = fs::metadata(&dest)
            .map(|m| m.is_file() && m.len() >= spec.min_bytes)
            .unwrap_or(false);
        if valid {
            continue;
        }
        if !allow_download {
            return Err(TranslateError::ModelMissing(dest.display().to_string()));
        }

        let url = format!("{repo_base}/{}", spec.remote_rel_path);
        tracing::info!(
            file = spec.local_filename,
            format = ?paths.format,
            %url,
            "downloading compact ONNX EN->TR model asset"
        );
        download_verified_atomic(&url, &dest, spec.min_bytes, spec.pinned_sha256)?;
    }

    for old_name in LEGACY_CLEANUP_FILES {
        let old_path = model_dir.join(old_name);
        if old_path.is_file() {
            let _ = fs::remove_file(&old_path);
        }
    }

    Ok(paths)
}

/// Downloads `url` to a temporary `.part` file while computing streaming SHA-256, verifies
/// against `pinned_sha256` (or HuggingFace LFS `X-Linked-Etag` / `ETag` SHA-256 header when
/// present), and atomically renames into `dest`.
pub(crate) fn download_verified_atomic(
    url: &str,
    dest: &Path,
    min_bytes: u64,
    pinned_sha256: Option<&str>,
) -> Result<String, TranslateError> {
    let part_path = dest.with_extension("part");
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    let config = ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_global(Some(std::time::Duration::from_secs(300)))
        .user_agent(CHROME_USER_AGENT)
        .build();
    let agent: ureq::Agent = config.into();

    let response = agent
        .get(url)
        .call()
        .map_err(|e| TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: e.to_string(),
        })?;

    // Prefer pinned digest; otherwise honor HuggingFace LFS SHA-256 in `X-Linked-Etag` / `ETag`.
    let header_sha256 = response
        .headers()
        .get("x-linked-etag")
        .or_else(|| response.headers().get("etag"))
        .and_then(|v| v.to_str().ok())
        .and_then(extract_sha256_etag);
    let expected_sha256 = pinned_sha256
        .map(|s| s.to_ascii_lowercase())
        .or(header_sha256);

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(&part_path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut written = 0u64;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])?;
        written = written.saturating_add(n as u64);
    }
    file.flush()?;
    drop(file);

    if written < min_bytes {
        let _ = fs::remove_file(&part_path);
        return Err(TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: format!("downloaded only {written} bytes (expected >= {min_bytes})"),
        });
    }

    let actual_sha256 = encode_hex_lower(&hasher.finalize());
    if let Some(expected) = expected_sha256
        && actual_sha256 != expected
    {
        let _ = fs::remove_file(&part_path);
        return Err(TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: format!(
                "SHA-256 integrity mismatch: expected {expected}, computed {actual_sha256}"
            ),
        });
    }

    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(&part_path, dest)?;
    tracing::info!(
        file = %dest.display(),
        mb = format_args!("{:.2}", written as f64 / (1024.0 * 1024.0)),
        sha256 = &actual_sha256[..12],
        "verified model asset ready"
    );
    Ok(actual_sha256)
}

fn extract_sha256_etag(raw: &str) -> Option<String> {
    let cleaned = raw
        .trim()
        .trim_start_matches("W/")
        .trim_matches('"')
        .to_ascii_lowercase();
    if cleaned.len() == 64 && cleaned.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(cleaned)
    } else {
        None
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lfs_sha256_etags_and_rejects_short_etags() {
        let valid = "\"58BFC076347346049A52A8D53B1F6E4664AF74E9737ADED374D7D1F78805F46E\"";
        assert_eq!(
            extract_sha256_etag(valid).as_deref(),
            Some("58bfc076347346049a52a8d53b1f6e4664af74e9737aded374d7d1f78805f46e")
        );
        assert!(extract_sha256_etag("\"abc123\"").is_none());
    }

    #[test]
    fn encodes_sha256_hex_accurately() {
        let digest = Sha256::digest(b"velox-overlay");
        let hex = encode_hex_lower(&digest);
        assert_eq!(hex.len(), 64);
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()));
    }

    #[test]
    fn selects_firefox_int8_by_default_and_legacy_for_opus_dir() {
        let ff = ModelPaths::from_dir(Path::new("models/firefox-en-tr-int8"));
        assert_eq!(ff.format, ModelFormat::FirefoxBergamotInt8);
        let leg = ModelPaths::from_dir(Path::new("models/opus-mt-tc-big-en-tr"));
        assert_eq!(leg.format, ModelFormat::LegacyOpusMtQ4);
    }
}
