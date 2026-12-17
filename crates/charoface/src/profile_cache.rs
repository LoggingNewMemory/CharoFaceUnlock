// CharoFaceUnlock - Rust based Face Unlock for Linux
// Copyright (C) 2026 Kana Wesley Yamada
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

//! Eager in-memory user profile cache (`Arc<UserProfile>`) for `charoface`.
//!
//! Preloads all enrolled `<username>.bin` profiles into RAM at daemon startup so PAM
//! authentication avoids disk I/O and bincode deserialization on the hot path, while
//! checking cheap `stat` metadata `(mtime, len)` so fresh `faceunlock-ctl enroll` updates
//! are picked up automatically without restarting `charoface`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;

use faceunlock_core::{CoreError, ProfileStore, UserProfile};
use tracing::{debug, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
}

struct CachedEntry {
    profile: Arc<UserProfile>,
    stamp: Option<FileStamp>,
}

/// Thread-safe eager-loaded cache of enrolled [`UserProfile`]s backed by a [`ProfileStore`].
pub struct ProfileCache<S> {
    store: S,
    data_dir: Option<PathBuf>,
    entries: RwLock<HashMap<String, CachedEntry>>,
}

impl<S: ProfileStore + Send + Sync> ProfileCache<S> {
    /// Creates a cache and eagerly preloads every enrolled user profile from `store` into RAM.
    pub fn eager_load(store: S, data_dir: Option<PathBuf>) -> Self {
        let mut map = HashMap::new();
        match store.list_users() {
            Ok(users) => {
                for username in users {
                    match store.load(&username) {
                        Ok(profile) => {
                            let stamp = data_dir
                                .as_ref()
                                .and_then(|dir| stat_profile(dir, &username));
                            map.insert(
                                username,
                                CachedEntry {
                                    profile: Arc::new(profile),
                                    stamp,
                                },
                            );
                        }
                        Err(err) => {
                            warn!(user = %username, error = %err, "Skipping unreadable profile during eager preload");
                        }
                    }
                }
            }
            Err(err) => {
                debug!(error = %err, "Profile directory not yet populated during eager preload");
            }
        }

        Self {
            store,
            data_dir,
            entries: RwLock::new(map),
        }
    }

    /// Returns the number of currently cached user profiles in RAM.
    pub fn cached_count(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Returns the user's [`Arc<UserProfile>`] from RAM if fresh, or reloads from disk if
    /// the underlying `<username>.bin` file was created/modified since last preload.
    pub fn get(&self, username: &str) -> Result<Arc<UserProfile>, CoreError> {
        let disk_stamp = self
            .data_dir
            .as_ref()
            .and_then(|dir| stat_profile(dir, username));

        if let Ok(guard) = self.entries.read()
            && let Some(entry) = guard.get(username)
        {
            // If we have a data_dir, verify the file still exists and wasn't updated.
            if self.data_dir.is_none() || (disk_stamp.is_some() && entry.stamp == disk_stamp) {
                return Ok(Arc::clone(&entry.profile));
            }
        }

        // Cache miss, stale stamp, or newly enrolled user -> load from store.
        match self.store.load(username) {
            Ok(profile) => {
                let arc = Arc::new(profile);
                if let Ok(mut guard) = self.entries.write() {
                    guard.insert(
                        username.to_owned(),
                        CachedEntry {
                            profile: Arc::clone(&arc),
                            stamp: disk_stamp,
                        },
                    );
                }
                Ok(arc)
            }
            Err(err) => {
                if let Ok(mut guard) = self.entries.write() {
                    guard.remove(username);
                }
                Err(err)
            }
        }
    }

    /// Persists `profile` to disk (mode `0600`) and updates the in-memory RAM cache immediately.
    pub fn save(&self, profile: &UserProfile) -> Result<(), CoreError> {
        self.store.save(profile)?;
        let username = profile.username().to_owned();
        let stamp = self
            .data_dir
            .as_ref()
            .and_then(|dir| stat_profile(dir, &username));
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(
                username,
                CachedEntry {
                    profile: Arc::new(profile.clone()),
                    stamp,
                },
            );
        }
        Ok(())
    }
}

fn stat_profile(data_dir: &Path, username: &str) -> Option<FileStamp> {
    let path = data_dir.join(format!("{username}.bin"));
    let meta = fs::metadata(path).ok()?;
    Some(FileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
    })
}

#[cfg(test)]
mod tests {
    use faceunlock_core::{
        BinaryFileProfileStore, Embedding, EnrolledEmbedding, PoseTarget, UserProfile,
    };

    use super::*;

    #[test]
    fn eager_cache_serves_from_ram_and_refreshes_on_disk_update() {
        let dir = std::env::temp_dir().join(format!(
            "charoface_cache_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = BinaryFileProfileStore::new(&dir);
        let emb1 = Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap();
        let prof1 = UserProfile::new(
            "alice",
            vec![EnrolledEmbedding::new(PoseTarget::Center, emb1)],
        )
        .unwrap();
        store.save(&prof1).unwrap();

        let cache = ProfileCache::eager_load(BinaryFileProfileStore::new(&dir), Some(dir.clone()));
        assert_eq!(cache.cached_count(), 1);

        let a1 = cache.get("alice").unwrap();
        let a2 = cache.get("alice").unwrap();
        assert!(
            Arc::ptr_eq(&a1, &a2),
            "cache hit must return same Arc from RAM"
        );

        // Update profile on disk with a 2nd embedding -> cache must detect new file size/mtime.
        let emb2 = Embedding::from_raw(&[0.0, 1.0, 0.0]).unwrap();
        let prof2 = UserProfile::new(
            "alice",
            vec![
                EnrolledEmbedding::new(
                    PoseTarget::Center,
                    Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
                ),
                EnrolledEmbedding::new(PoseTarget::Down, emb2),
            ],
        )
        .unwrap();
        store.save(&prof2).unwrap();

        let a3 = cache.get("alice").unwrap();
        assert_eq!(a3.entries().len(), 2);
        assert!(!Arc::ptr_eq(&a1, &a3));

        let _ = fs::remove_dir_all(&dir);
    }
}
