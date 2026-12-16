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

use std::fmt;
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

const PROFILE_FORMAT_VERSION: u32 = 2;

/// Appearance variant tagged on enrolled embeddings (supports separate without-glasses and
/// with-glasses data inside a single user profile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Appearance {
    #[default]
    Standard,
    WithGlasses,
}

impl fmt::Display for Appearance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Standard => f.write_str("standard"),
            Self::WithGlasses => f.write_str("glasses"),
        }
    }
}

/// One L2-normalized embedding tagged with its enrolled head orientation and appearance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnrolledEmbedding {
    pose: PoseTarget,
    appearance: Appearance,
    embedding: Embedding,
}

impl EnrolledEmbedding {
    pub const fn new(pose: PoseTarget, embedding: Embedding) -> Self {
        Self {
            pose,
            appearance: Appearance::Standard,
            embedding,
        }
    }

    pub const fn with_appearance(
        pose: PoseTarget,
        appearance: Appearance,
        embedding: Embedding,
    ) -> Self {
        Self {
            pose,
            appearance,
            embedding,
        }
    }

    #[inline]
    pub const fn pose(&self) -> PoseTarget {
        self.pose
    }

    #[inline]
    pub const fn appearance(&self) -> Appearance {
        self.appearance
    }

    #[inline]
    pub fn embedding(&self) -> &Embedding {
        &self.embedding
    }
}

/// Persisted facial identity profile for a single Linux user (zero raw image data).
///
/// Can hold embeddings for both [`Appearance::Standard`] (without glasses) and
/// [`Appearance::WithGlasses`] so authentication works seamlessly either way.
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
        let created_unix_secs = now_unix_secs();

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

    /// Returns the number of enrolled embeddings stored for `appearance`.
    pub fn count_for_appearance(&self, appearance: Appearance) -> usize {
        self.embeddings
            .iter()
            .filter(|e| e.appearance == appearance)
            .count()
    }

    /// Returns `true` if this profile includes enrolled embeddings with glasses.
    pub fn has_glasses(&self) -> bool {
        self.count_for_appearance(Appearance::WithGlasses) > 0
    }

    /// Replaces all embeddings matching `appearance` with `new_entries`, preserving all
    /// embeddings from other appearances (e.g. adding glasses data without erasing standard data).
    pub fn upsert_appearance(
        &mut self,
        appearance: Appearance,
        new_entries: Vec<EnrolledEmbedding>,
    ) -> Result<(), CoreError> {
        if new_entries.is_empty() {
            return Err(CoreError::EmptyProfile);
        }
        self.embeddings.retain(|e| e.appearance != appearance);
        for entry in new_entries {
            self.embeddings.push(EnrolledEmbedding::with_appearance(
                entry.pose,
                appearance,
                entry.embedding,
            ));
        }
        self.created_unix_secs = now_unix_secs();
        Ok(())
    }

    /// Removes all embeddings for `appearance`. Returns `Ok(true)` if remaining embeddings still
    /// form a valid non-empty profile, or `Ok(false)` if removing `appearance` leaves the profile
    /// empty (in which case the caller should delete the profile from storage).
    pub fn remove_appearance(&mut self, appearance: Appearance) -> bool {
        self.embeddings.retain(|e| e.appearance != appearance);
        !self.embeddings.is_empty()
    }

    /// Collects all unit-normalized [`Embedding`] vectors across all enrolled appearances.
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

    /// Computes the highest cosine similarity along with the matching [`Appearance`] and [`PoseTarget`].
    pub fn best_match(
        &self,
        live: &Embedding,
    ) -> Result<Option<(f32, Appearance, PoseTarget)>, CoreError> {
        let mut best: Option<(f32, Appearance, PoseTarget)> = None;
        for entry in &self.embeddings {
            let sim = live.similarity(&entry.embedding)?;
            if best.is_none_or(|(prev, _, _)| sim > prev) {
                best = Some((sim, entry.appearance, entry.pose));
            }
        }
        Ok(best)
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Serializes a validated batch of [`EnrolledEmbedding`] vectors for privileged hand-off.
pub fn encode_enrolled_batch(entries: &[EnrolledEmbedding]) -> Result<Vec<u8>, CoreError> {
    if entries.is_empty() {
        return Err(CoreError::EmptyProfile);
    }
    bincode::serialize(entries).map_err(|e| CoreError::ProfileSerialization(e.to_string()))
}

/// Deserializes a batch of [`EnrolledEmbedding`] vectors produced by [`encode_enrolled_batch`].
pub fn decode_enrolled_batch(bytes: &[u8]) -> Result<Vec<EnrolledEmbedding>, CoreError> {
    let entries: Vec<EnrolledEmbedding> =
        bincode::deserialize(bytes).map_err(|e| CoreError::ProfileSerialization(e.to_string()))?;
    if entries.is_empty() {
        return Err(CoreError::EmptyProfile);
    }
    Ok(entries)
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

        let tmp_path = self.dir.join(format!(
            ".{}.bin.tmp.{}",
            profile.username(),
            std::process::id()
        ));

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
            CoreError::ProfileIo(format!(
                "failed to chmod 0600 '{}': {e}",
                tmp_path.display()
            ))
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
        let emb_std = Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap();
        let emb_glasses = Embedding::from_raw(&[0.0, 1.0, 0.0]).unwrap();

        let mut profile = UserProfile::new(
            "yamada",
            vec![EnrolledEmbedding::new(PoseTarget::Center, emb_std.clone())],
        )
        .unwrap();
        assert!(!profile.has_glasses());

        // Merge with-glasses appearance without overwriting standard embeddings
        profile
            .upsert_appearance(
                Appearance::WithGlasses,
                vec![EnrolledEmbedding::with_appearance(
                    PoseTarget::Center,
                    Appearance::WithGlasses,
                    emb_glasses.clone(),
                )],
            )
            .unwrap();
        assert!(profile.has_glasses());
        assert_eq!(profile.count_for_appearance(Appearance::Standard), 1);
        assert_eq!(profile.count_for_appearance(Appearance::WithGlasses), 1);

        let saved_path = store.save(&profile).unwrap();
        let mode = fs::metadata(&saved_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "profile file must have strict 0600 permissions"
        );

        let mut loaded = store.load("yamada").unwrap();
        assert_eq!(loaded.username(), "yamada");
        assert_eq!(loaded.entries().len(), 2);
        let (sim, matched_app, _) = loaded.best_match(&emb_glasses).unwrap().unwrap();
        assert!((sim - 1.0).abs() < 1e-6);
        assert_eq!(matched_app, Appearance::WithGlasses);

        // Removing only glasses keeps standard profile intact
        assert!(loaded.remove_appearance(Appearance::WithGlasses));
        assert!(!loaded.has_glasses());
        assert_eq!(loaded.count_for_appearance(Appearance::Standard), 1);

        assert_eq!(store.list_users().unwrap(), vec!["yamada".to_string()]);

        store.delete("yamada").unwrap();
        assert!(store.list_users().unwrap().is_empty());

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
