//! Structured logging, rotating file sink, in-memory crash ring buffer,
//! and panic/FFI boundary capture for MonoidEngine.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::panic::UnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::error::{extract_panic_message, EngineError, LoggingError, MonoidResult};

/// Default ring buffer capacity (number of recent formatted log entries retained in RAM).
pub const DEFAULT_RING_CAPACITY: usize = 512;
/// Default maximum bytes per log file before rotating (monoid.log -> monoid.1.log).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Default number of rotated archive files to keep alongside monoid.log.
pub const DEFAULT_MAX_ROTATED_FILES: usize = 3;

/// Configuration for init_logging.
#[derive(Debug, Clone)]
pub struct LogConfig {
    pub level: LevelFilter,
    pub log_dir: Option<PathBuf>,
    pub ring_capacity: usize,
    pub max_file_bytes: u64,
    pub max_rotated_files: usize,
    pub stderr_enabled: bool,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: LevelFilter::Info,
            log_dir: None,
            ring_capacity: DEFAULT_RING_CAPACITY,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_rotated_files: DEFAULT_MAX_ROTATED_FILES,
            stderr_enabled: true,
        }
    }
}

/// One structured entry stored in the in-memory crash ring buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub timestamp_ms: u64,
    pub level: Level,
    pub target: String,
    pub thread: String,
    pub message: String,
}

impl LogEntry {
    pub fn format_line(&self) -> String {
        format!(
            "[{}] {:<5} [{}] [{}] {}",
            self.timestamp_ms, self.level, self.thread, self.target, self.message
        )
    }
}

/// Bounded FIFO ring buffer of recent log entries for instant crash dumps.
#[derive(Debug)]
pub struct LogRingBuffer {
    entries: VecDeque<LogEntry>,
    capacity: usize,
}

impl LogRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: VecDeque::with_capacity(cap),
            capacity: cap,
        }
    }

    pub fn push(&mut self, entry: LogEntry) {
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn recent(&self, max: usize) -> Vec<LogEntry> {
        let n = max.min(self.entries.len());
        let start = self.entries.len() - n;
        self.entries.iter().skip(start).cloned().collect()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Rotating file sink writing monoid.log (+ monoid.1.log, ...) into a directory.
pub struct FileLogSink {
    dir: PathBuf,
    file: File,
    bytes_written: u64,
    max_file_bytes: u64,
    max_rotated_files: usize,
}

impl FileLogSink {
    pub fn open(
        dir: &Path,
        max_file_bytes: u64,
        max_rotated_files: usize,
    ) -> Result<Self, LoggingError> {
        fs::create_dir_all(dir).map_err(|source| LoggingError::CreateDir {
            path: dir.to_path_buf(),
            source,
        })?;
        let active_path = dir.join("monoid.log");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&active_path)
            .map_err(|source| LoggingError::OpenLogFile {
                path: active_path.clone(),
                source,
            })?;
        let bytes_written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            dir: dir.to_path_buf(),
            file,
            bytes_written,
            max_file_bytes: max_file_bytes.max(256),
            max_rotated_files,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn write_line(&mut self, line: &str) -> Result<(), LoggingError> {
        let needed = (line.len() + 1) as u64;
        if self.bytes_written > 0 && self.bytes_written + needed > self.max_file_bytes {
            self.rotate()?;
        }
        writeln!(self.file, "{line}").map_err(|source| LoggingError::WriteLog { source })?;
        self.bytes_written += needed;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), LoggingError> {
        self.file
            .flush()
            .map_err(|source| LoggingError::WriteLog { source })
    }

    fn rotate(&mut self) -> Result<(), LoggingError> {
        let _ = self.file.flush();
        if self.max_rotated_files > 0 {
            let oldest = self
                .dir
                .join(format!("monoid.{}.log", self.max_rotated_files));
            if oldest.exists() {
                let _ = fs::remove_file(&oldest);
            }
            for idx in (1..self.max_rotated_files).rev() {
                let src = self.dir.join(format!("monoid.{idx}.log"));
                let dst = self.dir.join(format!("monoid.{}.log", idx + 1));
                if src.exists() {
                    let _ = fs::rename(&src, &dst);
                }
            }
            let active = self.dir.join("monoid.log");
            let first_rot = self.dir.join("monoid.1.log");
            if active.exists() {
                let _ = fs::rename(&active, &first_rot);
            }
        }
        let active_path = self.dir.join("monoid.log");
        self.file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&active_path)
            .map_err(|source| LoggingError::OpenLogFile {
                path: active_path,
                source,
            })?;
        self.bytes_written = 0;
        Ok(())
    }
}

/// Composite global logger writing to the ring buffer, rotating file sink, and platform sink.
pub struct MonoidLogger {
    ring: Mutex<LogRingBuffer>,
    file_sink: Mutex<Option<FileLogSink>>,
    log_dir: Mutex<Option<PathBuf>>,
    stderr_enabled: AtomicBool,
    #[cfg(target_os = "android")]
    android: android_logger::AndroidLogger,
}

impl MonoidLogger {
    fn new(config: &LogConfig) -> Self {
        Self {
            ring: Mutex::new(LogRingBuffer::new(config.ring_capacity)),
            file_sink: Mutex::new(None),
            log_dir: Mutex::new(config.log_dir.clone()),
            stderr_enabled: AtomicBool::new(config.stderr_enabled),
            #[cfg(target_os = "android")]
            android: android_logger::AndroidLogger::new(
                android_logger::Config::default()
                    .with_max_level(config.level)
                    .with_tag("MonoidEngine"),
            ),
        }
    }

    fn configure_file_sink(
        &self,
        dir: &Path,
        max_file_bytes: u64,
        max_rotated_files: usize,
    ) -> Result<(), LoggingError> {
        let sink = FileLogSink::open(dir, max_file_bytes, max_rotated_files)?;
        *self.log_dir.lock().unwrap_or_else(|p| p.into_inner()) = Some(dir.to_path_buf());
        *self.file_sink.lock().unwrap_or_else(|p| p.into_inner()) = Some(sink);
        Ok(())
    }

    fn record_entry(&self, entry: LogEntry) {
        let formatted = entry.format_line();
        if let Ok(mut ring) = self.ring.lock() {
            ring.push(entry);
        }
        if let Ok(mut guard) = self.file_sink.lock() {
            if let Some(sink) = guard.as_mut() {
                let _ = sink.write_line(&formatted);
            }
        }
        #[cfg(not(target_os = "android"))]
        if self.stderr_enabled.load(Ordering::Relaxed) {
            let _ = writeln!(std::io::stderr(), "{formatted}");
        }
    }
}

impl Log for MonoidLogger {
    fn enabled(&self, _metadata: &Metadata) -> bool {
        true
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        #[cfg(target_os = "android")]
        self.android.log(record);

        let thread = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let entry = LogEntry {
            timestamp_ms: now_epoch_ms(),
            level: record.level(),
            target: record.target().to_string(),
            thread,
            message: format!("{}", record.args()),
        };
        self.record_entry(entry);
    }

    fn flush(&self) {
        if let Ok(mut guard) = self.file_sink.lock() {
            if let Some(sink) = guard.as_mut() {
                let _ = sink.flush();
            }
        }
    }
}

static LOGGER: OnceLock<MonoidLogger> = OnceLock::new();
static PANIC_HOOK_ONCE: Once = Once::new();

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Initialize the global MonoidEngine logger. Safe to call multiple times; if a
/// log_dir is supplied on a subsequent call, the file sink is (re)configured.
pub fn init_logging(config: LogConfig) -> Result<(), LoggingError> {
    let mut newly_created = false;
    let logger = LOGGER.get_or_init(|| {
        newly_created = true;
        MonoidLogger::new(&config)
    });

    logger
        .stderr_enabled
        .store(config.stderr_enabled, Ordering::Relaxed);
    if let Some(dir) = &config.log_dir {
        logger.configure_file_sink(dir, config.max_file_bytes, config.max_rotated_files)?;
    }
    if newly_created {
        if log::set_logger(logger).is_ok() {
            log::set_max_level(config.level);
        }
    } else {
        log::set_max_level(config.level);
    }
    Ok(())
}

/// Configure or switch the active log directory on the global logger.
pub fn set_log_dir(dir: &Path) -> Result<(), LoggingError> {
    let logger = LOGGER.get_or_init(|| MonoidLogger::new(&LogConfig::default()));
    logger.configure_file_sink(dir, DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_ROTATED_FILES)
}

/// Return the active log directory if a file sink is configured.
pub fn current_log_dir() -> Option<PathBuf> {
    LOGGER
        .get()
        .and_then(|l| l.log_dir.lock().ok().and_then(|g| g.clone()))
}

/// Return up to max most recent log entries from the in-memory ring buffer.
pub fn recent_logs(max: usize) -> Vec<LogEntry> {
    LOGGER
        .get()
        .and_then(|l| l.ring.lock().ok().map(|r| r.recent(max)))
        .unwrap_or_default()
}

/// Format up to max recent log entries as newline-separated lines.
pub fn format_recent_logs(max: usize) -> String {
    recent_logs(max)
        .into_iter()
        .map(|e| e.format_line())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Flush any buffered file log writes to disk.
pub fn flush_logs() {
    if let Some(logger) = LOGGER.get() {
        logger.flush();
    }
}

/// Write a standalone crash report (crash-<timestamp_ms>.log) into dir containing
/// the crash context, location, thread name, message, and recent ring-buffer lines.
pub fn write_crash_dump_to(
    dir: &Path,
    context: &str,
    message: &str,
    location: Option<&str>,
    recent_tail: &str,
) -> Result<PathBuf, LoggingError> {
    fs::create_dir_all(dir).map_err(|source| LoggingError::CreateDir {
        path: dir.to_path_buf(),
        source,
    })?;
    let ts = now_epoch_ms();
    let path = dir.join(format!("crash-{ts}.log"));
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)
        .map_err(|source| LoggingError::OpenLogFile {
            path: path.clone(),
            source,
        })?;
    let thread = std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_string();
    writeln!(file, "=== MonoidEngine Crash Report ===")
        .map_err(|source| LoggingError::WriteLog { source })?;
    writeln!(file, "timestamp_ms: {ts}").map_err(|source| LoggingError::WriteLog { source })?;
    writeln!(file, "context:      {context}")
        .map_err(|source| LoggingError::WriteLog { source })?;
    writeln!(file, "thread:       {thread}").map_err(|source| LoggingError::WriteLog { source })?;
    if let Some(loc) = location {
        writeln!(file, "location:     {loc}")
            .map_err(|source| LoggingError::WriteLog { source })?;
    }
    writeln!(file, "message:      {message}")
        .map_err(|source| LoggingError::WriteLog { source })?;
    writeln!(file, "\n--- Recent Logs ---").map_err(|source| LoggingError::WriteLog { source })?;
    writeln!(file, "{recent_tail}").map_err(|source| LoggingError::WriteLog { source })?;
    file.flush()
        .map_err(|source| LoggingError::WriteLog { source })?;
    Ok(path)
}

/// Write a crash dump into the currently configured log directory, if any.
pub fn write_crash_dump(context: &str, message: &str, location: Option<&str>) -> Option<PathBuf> {
    let dir = current_log_dir()?;
    let tail = format_recent_logs(128);
    write_crash_dump_to(&dir, context, message, location, &tail).ok()
}

/// Install a global panic hook that logs the panic, flushes the active log file,
/// and writes a crash-<timestamp>.log dump into the configured log directory.
pub fn install_panic_hook() {
    PANIC_HOOK_ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = extract_panic_message(info.payload());
            let loc = info
                .location()
                .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
            let thread = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            log::error!(
                "PANIC on thread '{thread}' at {}: {msg}",
                loc.as_deref().unwrap_or("<unknown>")
            );
            flush_logs();
            let _ = write_crash_dump("panic_hook", &msg, loc.as_deref());
            prev(info);
        }));
    });
}

/// Execute f across an FFI or thread boundary, catching any Rust panic,
/// logging it, flushing logs, writing a crash dump if a log directory is configured,
/// and returning EngineError::Panic.
pub fn guard_boundary<T>(
    context: &'static str,
    f: impl FnOnce() -> T + UnwindSafe,
) -> MonoidResult<T> {
    match std::panic::catch_unwind(f) {
        Ok(val) => Ok(val),
        Err(payload) => {
            let message = extract_panic_message(payload.as_ref());
            log::error!("caught panic at boundary '{context}': {message}");
            flush_logs();
            let _ = write_crash_dump(context, &message, None);
            Err(EngineError::Panic { context, message })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_log_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "monoid_log_test_{tag}_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn ring_buffer_wraps_and_returns_recent() {
        let mut ring = LogRingBuffer::new(3);
        assert!(ring.is_empty());
        for i in 0..5u64 {
            ring.push(LogEntry {
                timestamp_ms: i,
                level: Level::Info,
                target: "test".into(),
                thread: "main".into(),
                message: format!("msg {i}"),
            });
        }
        assert_eq!(ring.len(), 3);
        let recent = ring.recent(2);
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].message, "msg 3");
        assert_eq!(recent[1].message, "msg 4");
        assert!(recent[1].format_line().contains("[main] [test] msg 4"));
        ring.clear();
        assert!(ring.is_empty());
    }

    #[test]
    fn file_sink_writes_flushes_and_rotates() {
        let dir = temp_log_dir("rotate");
        let mut sink = FileLogSink::open(&dir, 256, 2).expect("open sink");
        assert_eq!(sink.dir(), dir.as_path());
        for i in 0..25 {
            sink.write_line(&format!("[{i:02}] MonoidEngine rotation test payload line"))
                .expect("write line");
        }
        sink.flush().expect("flush");
        assert!(dir.join("monoid.log").exists());
        assert!(dir.join("monoid.1.log").exists());
        assert!(dir.join("monoid.2.log").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn crash_dump_writes_structured_report() {
        let dir = temp_log_dir("crash");
        let path = write_crash_dump_to(
            &dir,
            "jni_render",
            "surface lost unexpectedly",
            Some("renderer.rs:1187:13"),
            "[1] INFO [main] [pbrviz] frame started",
        )
        .expect("write crash dump");
        let body = fs::read_to_string(&path).expect("read dump");
        assert!(body.contains("MonoidEngine Crash Report"));
        assert!(body.contains("jni_render"));
        assert!(body.contains("surface lost unexpectedly"));
        assert!(body.contains("renderer.rs:1187:13"));
        assert!(body.contains("frame started"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn init_logging_and_guard_boundary_work_end_to_end() {
        let dir = temp_log_dir("global");
        init_logging(LogConfig {
            level: LevelFilter::Debug,
            log_dir: Some(dir.clone()),
            ring_capacity: 64,
            max_file_bytes: 64 * 1024,
            max_rotated_files: 2,
            stderr_enabled: false,
        })
        .expect("init logging");
        assert_eq!(current_log_dir().as_deref(), Some(dir.as_path()));

        log::info!("monoid logging smoke test");
        flush_logs();

        let tail = format_recent_logs(16);
        assert!(tail.contains("monoid logging smoke test"));

        let ok = guard_boundary("unit_ok", || 7 + 5).expect("ok boundary");
        assert_eq!(ok, 12);

        let err = guard_boundary("unit_panic", || panic!("simulated boundary crash")).unwrap_err();
        assert!(err.to_string().contains("unit_panic"));
        assert!(err.to_string().contains("simulated boundary crash"));

        let has_crash = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().starts_with("crash-"));
        assert!(has_crash, "expected crash-*.log in {}", dir.display());

        let _ = fs::remove_dir_all(&dir);
    }
}
