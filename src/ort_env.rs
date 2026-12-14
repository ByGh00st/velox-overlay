use std::sync::OnceLock;

use ort::environment::Environment;
use parking_lot::Mutex;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Returns the single process-wide ONNX Runtime `Environment`.
///
/// ONNX Runtime forbids creating more than one `Environment` per process. Serializing
/// initialization behind `ORT_INIT_LOCK` guarantees zero races even when OCR, NMT warmup,
/// preview translation, and Whisper initialize concurrently.
pub fn shared_ort_environment() -> Result<&'static Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let _guard = ORT_INIT_LOCK.lock();
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let built = ort::init().build().map_err(|e| e.to_string())?;
    let _ = ORT_ENV.set(built);
    ORT_ENV
        .get()
        .ok_or_else(|| "failed to store shared ONNX Runtime environment".to_string())
}
