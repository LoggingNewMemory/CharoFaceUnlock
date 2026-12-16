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

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::embedding::Embedding;
use crate::error::CoreError;
use crate::landmarks::PoseTarget;

/// Default system directory for persisted enrolled user embedding profiles.
pub const DEFAULT_USERS_DIR: &str = "/var/lib/faceunlockd/users";

const PROFILE_FORMAT_VERSION: u32 = 1;

/// One L2-normalized embedding tagged with the head orientation captured during enrollment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnrolledEmbedding {
    pose: PoseTarget,
    embedding: Embedding,
}

impl EnrolledEmbedding {
    pub const fn new(pose: PoseTarget, embedding: Embedding) -> Self {
        Self { pose, embedding }
    }

    #[inline]
    pub const fn pose(&self) -> PoseTarget {
        self.pose
    }

    #[inline]
    pub fn embedding(&self) -> &Embedding {
        &self.embedding
    }
}

/// Persisted facial identity profile for a single Linux user (zero raw image data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserProfile {
    version: u32,
    username: String,
    created_unix_secs: u64,
    embeddings: Vec<EnrolledEmbedding>,
}

impl UserProfile {
    /// Creates a validated [`UserProfile`] from non-empty enrolled embeddings.
    pub fn new(
        username: impl Into<String>,
        embeddings: Vec<EnrolledEmbedding>,
    ) -> Result<Self, CoreError> {
        let username = username.into();
        validate_username(&username)?;
        if embeddings.is_empty() {
            return Err(CoreError::EmptyProfile);
        }
        let created_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        Ok(Self {
            version: PROFILE_FORMAT_VERSION,
            username,
            created_unix_secs,
            embeddings,
        })
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[inline]
    pub fn username(&self) -> &str {
        &self.username
    }

    #[inline]
    pub fn created_unix_secs(&self) -> u64 {
        self.created_unix_secs
    }

    #[inline]
    pub fn entries(&self) -> &[EnrolledEmbedding] {
        &self.embeddings
    }

    /// Collects the unit-normalized [`Embedding`] vectors for identity matching.
    pub fn embeddings(&self) -> Vec<Embedding> {
        self.embeddings
            .iter()
            .map(|e| e.embedding.clone())
            .collect()
    }

    /// Computes the highest cosine similarity between `live` and any enrolled pose embedding.
    pub fn best_similarity(&self, live: &Embedding) -> Result<Option<f32>, CoreError> {
        live.best_match_score(self.embeddings.iter().map(|e| &e.embedding))
    }
}

/// Validates a Linux username against path traversal and control characters.
pub fn validate_username(username: &str) -> Result<(), CoreError> {
    if username.is_empty()
        || username.len() > 64
        || username == "."
        || username == ".."
        || !username
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(CoreError::InvalidUsername(username.to_owned()));
    }
    Ok(())
}

/// Storage contract for persisting and loading enrolled [`UserProfile`] records.
pub trait ProfileStore {
    fn save(&self, profile: &UserProfile) -> Result<PathBuf, CoreError>;
    fn load(&self, username: &str) -> Result<UserProfile, CoreError>;
    fn delete(&self, username: &str) -> Result<(), CoreError>;
    fn list_users(&self) -> Result<Vec<String>, CoreError>;
}

/// Binary file-backed [`ProfileStore`] writing `<dir>/<username>.bin` atomically with `0600` mode.
#[derive(Debug, Clone)]
pub struct BinaryFileProfileStore {
    dir: PathBuf,
}

impl BinaryFileProfileStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    #[inline]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn profile_path(&self, username: &str) -> Result<PathBuf, CoreError> {
        validate_username(username)?;
        Ok(self.dir.join(format!("{username}.bin")))
    }
}

impl ProfileStore for BinaryFileProfileStore {
    fn save(&self, profile: &UserProfile) -> Result<PathBuf, CoreError> {
        let final_path = self.profile_path(profile.username())?;
        fs::create_dir_all(&self.dir).map_err(|e| {
            CoreError::ProfileIo(format!(
                "failed to create directory '{}': {e}",
                self.dir.display()
            ))
        })?;
        // Restrict directory permissions to owner rwx (0700) when possible.
        let _ = fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o700));

        let payload = bincode::serialize(profile)
            .map_err(|e| CoreError::ProfileSerialization(e.to_string()))?;

        let tmp_path = self
            .dir
            .join(format!(".{}.bin.tmp.{}", profile.username(), std::process::id()));

        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| {
                CoreError::ProfileIo(format!(
                    "failed to open temp profile '{}': {e}",
                    tmp_path.display()
                ))
            })?;

        file.write_all(&payload)
            .and_then(|()| file.sync_all())
            .map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                CoreError::ProfileIo(format!(
                    "failed to write profile '{}': {e}",
                    tmp_path.display()
                ))
            })?;

        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            CoreError::ProfileIo(format!("failed to chmod 0600 '{}': {e}", tmp_path.display()))
        })?;

        fs::rename(&tmp_path, &final_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            CoreError::ProfileIo(format!(
                "failed to commit profile '{}': {e}",
                final_path.display()
            ))
        })?;

        Ok(final_path)
    }

    fn load(&self, username: &str) -> Result<UserProfile, CoreError> {
        let path = self.profile_path(username)?;
        let bytes = fs::read(&path).map_err(|e| {
            CoreError::ProfileIo(format!("failed to read profile '{}': {e}", path.display()))
        })?;
        let profile: UserProfile = bincode::deserialize(&bytes)
            .map_err(|e| CoreError::ProfileSerialization(e.to_string()))?;
        validate_username(profile.username())?;
        if profile.entries().is_empty() {
            return Err(CoreError::EmptyProfile);
        }
        Ok(profile)
    }

    fn delete(&self, username: &str) -> Result<(), CoreError> {
        let path = self.profile_path(username)?;
        fs::remove_file(&path).map_err(|e| {
            CoreError::ProfileIo(format!(
                "failed to delete profile '{}': {e}",
                path.display()
            ))
        })
    }

    fn list_users(&self) -> Result<Vec<String>, CoreError> {
        if !self.dir.exists() {
            return Ok(Vec::new());
        }
        let mut users = Vec::new();
        let entries = fs::read_dir(&self.dir).map_err(|e| {
            CoreError::ProfileIo(format!(
                "failed to read directory '{}': {e}",
                self.dir.display()
            ))
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| CoreError::ProfileIo(e.to_string()))?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("bin")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && validate_username(stem).is_ok()
            {
                users.push(stem.to_owned());
            }
        }
        users.sort();
        Ok(users)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_path_traversal_usernames() {
        assert!(validate_username("../root").is_err());
        assert!(validate_username("a/b").is_err());
        assert!(validate_username("").is_err());
        assert!(validate_username("..").is_err());
        assert!(validate_username("yamada").is_ok());
        assert!(validate_username("kana_w.yamada-1").is_ok());
    }

    #[test]
    fn binary_store_roundtrip_sets_0600_permissions() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "charo_faceunlock_profile_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);

        let store = BinaryFileProfileStore::new(&tmp_dir);
        let emb = Embedding::from_raw(&[1.0, 2.0, 3.0]).unwrap();
        let profile = UserProfile::new(
            "yamada",
            vec![EnrolledEmbedding::new(PoseTarget::Center, emb.clone())],
        )
        .unwrap();

        let saved_path = store.save(&profile).unwrap();
        let mode = fs::metadata(&saved_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "profile file must have strict 0600 permissions");

        let loaded = store.load("yamada").unwrap();
        assert_eq!(loaded.username(), "yamada");
        assert_eq!(loaded.entries().len(), 1);
        assert_eq!(loaded.entries()[0].pose(), PoseTarget::Center);
        assert!((loaded.best_similarity(&emb).unwrap().unwrap() - 1.0).abs() < 1e-6);

        assert_eq!(store.list_users().unwrap(), vec!["yamada".to_string()]);

        store.delete("yamada").unwrap();
        assert!(store.list_users().unwrap().is_empty());

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
