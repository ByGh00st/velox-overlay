use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::error::TranslateError;

const HF_REPO_BASE: &str = "https://huggingface.co/onnx-community/opus-mt-tc-big-en-tr/resolve/main";
const CHROME_USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

pub struct ModelAssetSpec {
    pub remote_rel_path: &'static str,
    pub local_filename: &'static str,
    pub min_bytes: u64,
}

/// Compact 2-file ONNX layout (`encoder_model_int8.onnx` 129 MB + single merged
/// `decoder_model_merged_q4.onnx` 288 MB), eliminating 454 MB of duplicate decoder weights.
pub const EN_TR_ASSETS: &[ModelAssetSpec] = &[
    ModelAssetSpec {
        remote_rel_path: "onnx/encoder_model_int8.onnx",
        local_filename: "encoder_model_int8.onnx",
        min_bytes: 1_000_000,
    },
    ModelAssetSpec {
        remote_rel_path: "onnx/decoder_model_merged_q4.onnx",
        local_filename: "decoder_model_merged_q4.onnx",
        min_bytes: 1_000_000,
    },
    ModelAssetSpec {
        remote_rel_path: "tokenizer.json",
        local_filename: "tokenizer.json",
        min_bytes: 100_000,
    },
    ModelAssetSpec {
        remote_rel_path: "vocab.json",
        local_filename: "vocab.json",
        min_bytes: 100_000,
    },
    ModelAssetSpec {
        remote_rel_path: "config.json",
        local_filename: "config.json",
        min_bytes: 200,
    },
    ModelAssetSpec {
        remote_rel_path: "generation_config.json",
        local_filename: "generation_config.json",
        min_bytes: 50,
    },
];

/// Legacy duplicate decoder files cleaned up automatically after migrating to merged Q4.
const LEGACY_CLEANUP_FILES: &[&str] = &[
    "decoder_model_int8.onnx",
    "decoder_with_past_model_int8.onnx",
];

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub encoder: PathBuf,
    pub decoder_merged: PathBuf,
    pub tokenizer: PathBuf,
    pub vocab: PathBuf,
    pub config: PathBuf,
    pub generation_config: PathBuf,
}

impl ModelPaths {
    pub fn from_dir(dir: &Path) -> Self {
        Self {
            encoder: dir.join("encoder_model_int8.onnx"),
            decoder_merged: dir.join("decoder_model_merged_q4.onnx"),
            tokenizer: dir.join("tokenizer.json"),
            vocab: dir.join("vocab.json"),
            config: dir.join("config.json"),
            generation_config: dir.join("generation_config.json"),
        }
    }

    pub fn all_present(&self) -> bool {
        let base = self.encoder.parent().unwrap_or(Path::new("."));
        EN_TR_ASSETS.iter().all(|spec| {
            let p = base.join(spec.local_filename);
            fs::metadata(&p)
                .map(|m| m.is_file() && m.len() >= spec.min_bytes)
                .unwrap_or(false)
        })
    }
}

/// Ensures all compact ONNX model files exist in `model_dir`, downloading missing ones atomically.
pub fn ensure_en_tr_model(model_dir: &Path, allow_download: bool) -> Result<ModelPaths, TranslateError> {
    fs::create_dir_all(model_dir)?;
    let paths = ModelPaths::from_dir(model_dir);

    for spec in EN_TR_ASSETS {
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

        let url = format!("{HF_REPO_BASE}/{}", spec.remote_rel_path);
        tracing::info!(file = spec.local_filename, %url, "downloading compact ONNX EN->TR model asset");
        download_file_atomic(&url, &dest, spec.min_bytes)?;
    }

    // Remove legacy duplicate decoder files if present to reclaim ~742 MB disk space.
    for old_name in LEGACY_CLEANUP_FILES {
        let old_path = model_dir.join(old_name);
        if old_path.is_file() {
            let _ = fs::remove_file(&old_path);
        }
    }

    Ok(paths)
}

fn download_file_atomic(url: &str, dest: &Path, min_bytes: u64) -> Result<(), TranslateError> {
    let part_path = dest.with_extension("part");
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(300)))
        .user_agent(CHROME_USER_AGENT)
        .build();
    let agent: ureq::Agent = config.into();

    let response = agent.get(url).call().map_err(|e| TranslateError::DownloadFailed {
        url: url.to_string(),
        reason: e.to_string(),
    })?;

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(&part_path)?;
    let written = io::copy(&mut reader, &mut file)?;
    file.flush()?;
    drop(file);

    if written < min_bytes {
        let _ = fs::remove_file(&part_path);
        return Err(TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: format!("downloaded only {written} bytes (expected >= {min_bytes})"),
        });
    }

    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(&part_path, dest)?;
    tracing::info!(
        file = %dest.display(),
        mb = format_args!("{:.2}", written as f64 / (1024.0 * 1024.0)),
        "model asset ready"
    );
    Ok(())
}
