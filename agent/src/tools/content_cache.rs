//! Content cache for grep tool to avoid repeated disk reads.
//!
//! Caches file contents in memory (64MB total, 512KB per file max, 2s TTL).
//! Invalidated on writes via fingerprint checks and explicit hooks.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use tracing::debug;

use super::FileKey;

/// Total bytes every entry may hold.
const MAX_TOTAL_BYTES: usize = 64 * 1024 * 1024;
/// One file never gets more than this, so a single 512MB log
/// cannot evict the whole cache.
const MAX_FILE_BYTES: usize = 512 * 1024;
const TTL: Duration = Duration::from_secs(2);
/// Dead entries are only swept once the map reaches this many.
const PRUNE_AT: usize = 512;

/// Canonical path + (mtime, len) at read time.
/// Both, not mtime alone: a formatter or `git stash` rewrites a file
/// without changing content, and mtime granularity can hide a rewrite
/// inside one tick.
#[derive(Clone, PartialEq, Eq)]
struct Fingerprint {
    mtime: SystemTime,
    len: u64,
}

struct Entry {
    key: FileKey,
    fingerprint: Fingerprint,
    bytes: Arc<[u8]>,
    inserted: Instant,
}

#[derive(Default)]
pub struct ContentCache {
    entries: Mutex<HashMap<FileKey, Entry>>,
    bytes: AtomicUsize,
}

static CACHE: LazyLock<ContentCache> = LazyLock::new(ContentCache::default);

impl ContentCache {
    /// Get cached content for a file, or None if miss/stale.
    pub fn read(&self, path: &Path) -> Option<Arc<[u8]>> {
        let key = FileKey::new(path);
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);

        if let Some(entry) = entries.get(&key) {
            // Check if still valid via fingerprint
            if let Ok(meta) = fs::metadata(path)
                && let Ok(mtime) = meta.modified()
            {
                let current = Fingerprint {
                    mtime,
                    len: meta.len(),
                };
                if current == entry.fingerprint {
                    return Some(entry.bytes.clone());
                }
            }
            // Fingerprint mismatch, will be replaced on next insert
        }

        None
    }

    /// Insert content into cache. Evicts oldest if over budget.
    pub fn insert(&self, path: &Path) {
        let key = FileKey::new(path);

        // Don't cache files over the per-file limit
        let meta = match fs::metadata(path) {
            Ok(m) if m.len() <= MAX_FILE_BYTES as u64 => m,
            _ => return,
        };

        let mtime = match meta.modified() {
            Ok(t) => t,
            Err(_) => return,
        };

        let bytes: Arc<[u8]> = match fs::read(path) {
            Ok(b) => Arc::from(b.into_boxed_slice()),
            Err(_) => return,
        };

        let fingerprint = Fingerprint {
            mtime,
            len: meta.len(),
        };

        let entry = Entry {
            key: key.clone(),
            fingerprint,
            bytes: bytes.clone(),
            inserted: Instant::now(),
        };

        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);

        // Make room if needed
        self.make_room(bytes.len(), &mut entries);

        entries.insert(key, entry);
        self.bytes.fetch_add(bytes.len(), Ordering::Relaxed);

        // Sweep expired entries if map is large
        if entries.len() >= PRUNE_AT {
            self.sweep_expired(&mut entries);
        }
    }

    /// Invalidate a file from cache.
    pub fn invalidate(&self, path: &Path) {
        let key = FileKey::new(path);
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);

        if let Some(entry) = entries.remove(&key) {
            self.bytes.fetch_sub(entry.bytes.len(), Ordering::Relaxed);
        }
    }

    /// Evict oldest entries until under budget.
    fn make_room(&self, need: usize, entries: &mut HashMap<FileKey, Entry>) {
        while self.bytes.load(Ordering::Relaxed) + need > MAX_TOTAL_BYTES {
            // Find oldest inserted entry
            let Some(oldest) = entries
                .values()
                .min_by_key(|e| (e.inserted, e.key.as_path().to_string_lossy().to_string()))
                .map(|e| e.key.clone())
            else {
                return;
            };

            if let Some(gone) = entries.remove(&oldest) {
                self.bytes.fetch_sub(gone.bytes.len(), Ordering::Relaxed);
                debug!(path = %oldest.as_path().display(), "content cache eviction");
            }
        }
    }

    /// Remove entries that have exceeded TTL.
    fn sweep_expired(&self, entries: &mut HashMap<FileKey, Entry>) {
        let now = Instant::now();
        entries.retain(|_, entry| {
            let age = now.duration_since(entry.inserted);
            if age > TTL {
                self.bytes.fetch_sub(entry.bytes.len(), Ordering::Relaxed);
                false
            } else {
                true
            }
        });
    }
}

/// Get the global content cache instance.
pub fn global() -> &'static ContentCache {
    &CACHE
}