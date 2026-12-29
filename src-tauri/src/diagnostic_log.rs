use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::reload;
use tracing_subscriber::util::SubscriberInitExt;

const MAX_LOG_BYTES: u64 = 4 * 1024 * 1024;
const BACKUP_COUNT: usize = 3;

static DIAGNOSTIC_LOG: OnceLock<DiagnosticLog> = OnceLock::new();
static FILTER_HANDLE: OnceLock<reload::Handle<EnvFilter, tracing_subscriber::Registry>> =
    OnceLock::new();

#[derive(Clone)]
struct DiagnosticLog(Arc<DiagnosticLogInner>);

struct DiagnosticLogInner {
    path: PathBuf,
    enabled: AtomicBool,
    write_lock: Mutex<()>,
}

impl DiagnosticLog {
    fn new(path: PathBuf) -> Self {
        Self(Arc::new(DiagnosticLogInner {
            path,
            enabled: AtomicBool::new(false),
            write_lock: Mutex::new(()),
        }))
    }

    fn set_enabled(&self, enabled: bool) {
        self.0.enabled.store(enabled, Ordering::Release);
        if enabled {
            let _guard = self
                .0
                .write_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.rotate_if_needed(0);
        }
    }

    fn rotate_if_needed(&self, incoming_bytes: u64) {
        let current_size = fs::metadata(&self.0.path).map_or(0, |metadata| metadata.len());
        if current_size.saturating_add(incoming_bytes) <= MAX_LOG_BYTES {
            return;
        }

        let oldest = backup_path(&self.0.path, BACKUP_COUNT);
        let _ = fs::remove_file(oldest);
        for index in (1..BACKUP_COUNT).rev() {
            let from = backup_path(&self.0.path, index);
            let to = backup_path(&self.0.path, index + 1);
            if from.exists() {
                let _ = fs::rename(from, to);
            }
        }
        if self.0.path.exists() {
            let _ = fs::rename(&self.0.path, backup_path(&self.0.path, 1));
        }
    }

    fn append(&self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() || !self.0.enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self
            .0
            .write_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.0.enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let bytes = &bytes[..bytes.len().min(MAX_LOG_BYTES as usize)];
        self.rotate_if_needed(bytes.len() as u64);
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.0.path)?
            .write_all(bytes)
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for DiagnosticLog {
    type Writer = BufferedDiagnosticWriter;

    fn make_writer(&'a self) -> Self::Writer {
        BufferedDiagnosticWriter {
            log: self.clone(),
            buffer: Vec::with_capacity(512),
        }
    }
}

struct BufferedDiagnosticWriter {
    log: DiagnosticLog,
    buffer: Vec<u8>,
}

impl Write for BufferedDiagnosticWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.buffer.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for BufferedDiagnosticWriter {
    fn drop(&mut self) {
        let _ = self.log.append(&self.buffer);
    }
}

fn backup_path(path: &std::path::Path, index: usize) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{index}"));
    path.with_file_name(name)
}

/// Installs the global `tracing` subscriber with a rotating opt-in diagnostic file writer (`velox.log`).
pub fn initialize() {
    let log_dir = velox_overlay::config::default_app_data_dir();
    let _ = fs::create_dir_all(&log_dir);
    let log = DiagnosticLog::new(log_dir.join("velox.log"));
    let (filter, handle) = reload::Layer::new(EnvFilter::new("warn"));
    let subscriber = tracing_subscriber::registry().with(filter).with(
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(log.clone()),
    );
    if subscriber.try_init().is_ok() {
        let _ = FILTER_HANDLE.set(handle);
        let _ = DIAGNOSTIC_LOG.set(log);
    }
}

/// Enables or disables verbose `debug`-level file diagnostics dynamically at runtime.
pub fn set_enabled(enabled: bool) {
    if let Some(log) = DIAGNOSTIC_LOG.get() {
        log.set_enabled(enabled);
    }
    if let Some(filter) = FILTER_HANDLE.get() {
        // Diagnostics include per-scan OCR/merge/render traces; keep them available when the
        // user explicitly enables file logging. The writer remains disabled and WARN-only by
        // default, so DEBUG events are neither formatted to disk nor written while opted out.
        let level = if enabled { "debug" } else { "warn" };
        let _ = filter.reload(EnvFilter::new(level));
    }
    if enabled {
        tracing::info!("diagnostic logging enabled from Settings");
    }
}

/// Returns `true` when diagnostic file logging is currently enabled.
pub fn is_enabled() -> bool {
    DIAGNOSTIC_LOG
        .get()
        .is_some_and(|log| log.0.enabled.load(Ordering::Acquire))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_are_opt_in_and_large_logs_rotate_with_bounded_backups() {
        let path = std::env::temp_dir().join(format!(
            "velox-diagnostic-log-{}-{}.log",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let log = DiagnosticLog::new(path.clone());

        log.append(b"disabled").unwrap();
        assert!(!path.exists());

        log.set_enabled(true);
        log.append(&vec![b'x'; MAX_LOG_BYTES as usize]).unwrap();
        log.append(b"next entry\n").unwrap();
        assert_eq!(
            fs::metadata(backup_path(&path, 1)).unwrap().len(),
            MAX_LOG_BYTES
        );
        assert_eq!(fs::read(&path).unwrap(), b"next entry\n");

        log.set_enabled(false);
        log.append(b"disabled again").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"next entry\n");

        for index in 0..=BACKUP_COUNT {
            let _ = fs::remove_file(backup_path(&path, index.max(1)));
        }
        let _ = fs::remove_file(path);
    }
}
