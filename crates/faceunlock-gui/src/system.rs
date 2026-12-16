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

//! Linux system integration layer for `faceunlock-gui`: live `faceunlockd` IPC
//! (`Ping`, `ProfileInfo`, `Authenticate`), `/etc/pam.d/*` inspection and atomic
//! synchronization via `pkexec setup.sh --sync-services`, `journalctl` event parsing,
//! ONNX model inventory, and privileged profile commits.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use faceunlock_core::{
    Appearance, AuthFailureReason, AuthPolicy, AuthRequest, BinaryFileProfileStore,
    DEFAULT_SOCKET_PATH, DEFAULT_USERS_DIR, EnrolledEmbedding, IpcRequest, IpcResponse,
    ProfileStore, encode_enrolled_batch, read_message, write_message,
};

const SYSTEM_MODELS_DIR: &str = "/usr/share/faceunlock/models";
const MODEL_FILES: [&str; 5] = [
    "yunet.onnx",
    "minifasnet_v2.onnx",
    "minifasnet_v1se.onnx",
    "mobilefacenet.onnx",
    "facemesh.onnx",
];

/// Current state of a single Linux-PAM integration slot.
#[derive(Debug, Clone)]
pub struct PamServiceEntry {
    pub id: String,
    pub display_name: String,
    pub subtitle: String,
    pub available: bool,
    pub enabled: bool,
    pub raw_line: Option<String>,
}

/// One parsed authentication record from `journalctl -u faceunlockd`.
#[derive(Debug, Clone)]
pub struct AuthEvent {
    pub title: String,
    pub detail: String,
    pub metrics: String,
    pub outcome: AuthEventOutcome,
    pub similarity: Option<f32>,
    pub elapsed_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthEventOutcome {
    Authenticated,
    Fallback,
    LowLight,
    SpoofBlocked,
}

/// On-disk status of one required ONNX model.
#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub filename: String,
    pub present: bool,
    pub size_bytes: u64,
}

/// Snapshot of local profile enrollment metadata queried via `SO_PEERCRED`-verified IPC.
#[derive(Debug, Clone)]
pub struct ProfileSummary {
    pub username: String,
    pub uid: u32,
    pub profile_path: PathBuf,
    pub profile_exists: bool,
    pub standard_vectors: usize,
    pub glasses_vectors: usize,
    pub total_vectors: usize,
    pub created_unix_secs: Option<u64>,
}

/// Complete read-only snapshot rendered by the GUI.
#[derive(Debug, Clone)]
pub struct SystemSnapshot {
    pub daemon_online: bool,
    pub daemon_version: Option<String>,
    pub daemon_ping_ms: Option<u64>,
    pub active_policy: AuthPolicy,
    pub pam_timeout_ms: u64,
    pub socket_path: String,
    pub pam_so_size_kb: Option<u64>,
    pub models_dir: PathBuf,
    pub models: Vec<ModelStatus>,
    pub total_models_mb: f64,
    pub pam_services: Vec<PamServiceEntry>,
    pub profile: ProfileSummary,
    pub events: Vec<AuthEvent>,
    pub avg_similarity: Option<f32>,
    pub avg_unlock_secs: Option<f32>,
    pub raw_logs: String,
}

/// Result returned from a live `IpcRequest::Authenticate` call.
#[derive(Debug, Clone)]
pub enum LiveAuthOutcome {
    Authenticated { similarity: f32, elapsed_ms: u64 },
    Failed { message: String },
}

/// Result returned from a background system action.
#[derive(Debug, Clone)]
pub enum ActionResult {
    Snapshot(Box<SystemSnapshot>),
    LiveAuth(LiveAuthOutcome),
    CommandFeedback(Result<String, String>),
}

/// Contract for querying and controlling the local CharoFaceUnlock installation.
pub trait SystemBackend: Send + Sync {
    fn collect_snapshot(&self) -> SystemSnapshot;
    fn run_live_auth(&self, username: &str, policy: AuthPolicy, timeout_ms: u64)
    -> LiveAuthOutcome;
    fn apply_pam_config(
        &self,
        policy: AuthPolicy,
        timeout_ms: u64,
        services: &[String],
    ) -> Result<String, String>;
    fn remove_all_pam(&self) -> Result<String, String>;
    fn commit_enrolled_appearance(
        &self,
        username: &str,
        appearance: Appearance,
        entries: &[EnrolledEmbedding],
    ) -> Result<String, String>;
    fn remove_profile(&self, username: &str, glasses_only: bool) -> Result<String, String>;
    fn restart_daemon(&self) -> Result<String, String>;
}

/// Production Linux implementation talking to `faceunlockd`, `/etc/pam.d/*`, and `journalctl`.
#[derive(Debug, Clone)]
pub struct LinuxSystemBackend {
    socket_path: PathBuf,
    pam_dir: PathBuf,
    vendor_pam_dir: PathBuf,
    setup_script: Option<PathBuf>,
    ctl_binary: PathBuf,
}

impl Default for LinuxSystemBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxSystemBackend {
    pub fn new() -> Self {
        Self {
            socket_path: PathBuf::from(DEFAULT_SOCKET_PATH),
            pam_dir: PathBuf::from("/etc/pam.d"),
            vendor_pam_dir: PathBuf::from("/usr/lib/pam.d"),
            setup_script: locate_setup_script(),
            ctl_binary: locate_ctl_binary(),
        }
    }

    fn ping_daemon(&self) -> (bool, Option<String>, Option<u64>) {
        let start = std::time::Instant::now();
        let Ok(mut stream) = UnixStream::connect(&self.socket_path) else {
            return (false, None, None);
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(800)));
        if write_message(&mut stream, &IpcRequest::Ping).is_err() {
            return (false, None, None);
        }
        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::Pong { version }) => (
                true,
                Some(version),
                Some(start.elapsed().as_millis() as u64),
            ),
            _ => (false, None, None),
        }
    }

    fn query_profile_info_ipc(&self, username: &str) -> Option<ProfileSummary> {
        let mut stream = UnixStream::connect(&self.socket_path).ok()?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(800)));
        write_message(
            &mut stream,
            &IpcRequest::ProfileInfo {
                username: username.to_owned(),
            },
        )
        .ok()?;
        match read_message::<_, IpcResponse>(&mut stream).ok()? {
            IpcResponse::ProfileInfo {
                username,
                enrolled,
                standard_vectors,
                glasses_vectors,
                total_vectors,
                created_unix_secs,
            } => Some(ProfileSummary {
                uid: unsafe { libc::geteuid() },
                profile_path: PathBuf::from(DEFAULT_USERS_DIR).join(format!("{username}.bin")),
                username,
                profile_exists: enrolled,
                standard_vectors,
                glasses_vectors,
                total_vectors,
                created_unix_secs,
            }),
            _ => None,
        }
    }

    fn inspect_pam_services(&self) -> (Vec<PamServiceEntry>, AuthPolicy, u64) {
        let mut detected_policy: Option<AuthPolicy> = None;
        let mut detected_timeout: Option<u64> = None;

        // 1. KDE Lock Screen (prefer native Plasma 6.8+ kde-face, fall back to kde)
        let kde_face_line = find_pam_faceunlock_line(&self.pam_dir.join("kde-face"));
        let kde_legacy_line = find_pam_faceunlock_line(&self.pam_dir.join("kde"));
        let kde_available = self.service_available("kde");
        let (kde_enabled, kde_uses_face, kde_line) = if let Some(line) = kde_face_line {
            (true, true, Some(line))
        } else if let Some(line) = kde_legacy_line {
            (true, false, Some(line))
        } else {
            (false, false, None)
        };
        if let Some(ref line) = kde_line {
            update_detected_policy(line, &mut detected_policy, &mut detected_timeout);
        }

        // 2. Polkit
        let polkit_line = find_pam_faceunlock_line(&self.pam_dir.join("polkit-1"));
        if let Some(ref line) = polkit_line {
            update_detected_policy(line, &mut detected_policy, &mut detected_timeout);
        }

        // 3. Display Manager (prefer sddm if installed, otherwise plasmalogin)
        let dm_id = if self.service_available("sddm") {
            "sddm"
        } else {
            "plasmalogin"
        };
        let dm_available = self.service_available(dm_id);
        let dm_line = find_pam_faceunlock_line(&self.pam_dir.join(dm_id));
        if let Some(ref line) = dm_line {
            update_detected_policy(line, &mut detected_policy, &mut detected_timeout);
        }

        // 4. Terminal sudo
        let sudo_line = find_pam_faceunlock_line(&self.pam_dir.join("sudo"));
        if let Some(ref line) = sudo_line {
            update_detected_policy(line, &mut detected_policy, &mut detected_timeout);
        }

        let kde_sub = if kde_uses_face {
            "Native kde-face direct unlock (no Unlock button)".to_string()
        } else {
            "kscreenlocker auto-starts on wake".to_string()
        };

        let entries = vec![
            PamServiceEntry {
                id: "kde".to_string(),
                display_name: if kde_uses_face {
                    "KDE Lock Screen (kde-face)".to_string()
                } else {
                    "KDE Lock Screen (kde)".to_string()
                },
                subtitle: kde_sub,
                available: kde_available,
                enabled: kde_enabled,
                raw_line: kde_line,
            },
            PamServiceEntry {
                id: "polkit-1".to_string(),
                display_name: "Polkit Elevation (polkit-1)".to_string(),
                subtitle: "Desktop administrator prompts".to_string(),
                available: self.service_available("polkit-1"),
                enabled: polkit_line.is_some(),
                raw_line: polkit_line,
            },
            PamServiceEntry {
                id: dm_id.to_string(),
                display_name: format!("Display Manager ({dm_id})"),
                subtitle: "Boot login · press Enter to scan".to_string(),
                available: dm_available,
                enabled: dm_line.is_some(),
                raw_line: dm_line,
            },
            PamServiceEntry {
                id: "sudo".to_string(),
                display_name: "Terminal Sudo (sudo)".to_string(),
                subtitle: "CLI authentication prompts".to_string(),
                available: self.service_available("sudo"),
                enabled: sudo_line.is_some(),
                raw_line: sudo_line,
            },
        ];

        (
            entries,
            detected_policy.unwrap_or(AuthPolicy::PassiveAndBlink),
            detected_timeout.unwrap_or(5000),
        )
    }

    fn service_available(&self, svc: &str) -> bool {
        self.pam_dir.join(svc).exists() || self.vendor_pam_dir.join(svc).exists()
    }

    fn inspect_models(&self) -> (PathBuf, Vec<ModelStatus>, f64) {
        let dir = resolve_models_dir();
        let mut total_bytes: u64 = 0;
        let models = MODEL_FILES
            .iter()
            .map(|name| {
                let path = dir.join(name);
                match fs::metadata(&path) {
                    Ok(meta) => {
                        total_bytes += meta.len();
                        ModelStatus {
                            filename: (*name).to_string(),
                            present: true,
                            size_bytes: meta.len(),
                        }
                    }
                    Err(_) => ModelStatus {
                        filename: (*name).to_string(),
                        present: false,
                        size_bytes: 0,
                    },
                }
            })
            .collect();
        let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);
        (dir, models, total_mb)
    }

    fn inspect_profile(&self) -> ProfileSummary {
        let username = std::env::var("USER").unwrap_or_else(|_| "user".to_string());

        // 1. Prefer live `SO_PEERCRED`-verified IPC query to `faceunlockd` (works as non-root UID 1000).
        if let Some(info) = self.query_profile_info_ipc(&username) {
            return info;
        }

        // 2. Fallback to direct file read (works when running as root or with custom local dir).
        let uid = unsafe { libc::geteuid() };
        let profile_path = PathBuf::from(DEFAULT_USERS_DIR).join(format!("{username}.bin"));
        let store = BinaryFileProfileStore::new(DEFAULT_USERS_DIR);
        if let Ok(profile) = store.load(&username) {
            return ProfileSummary {
                username,
                uid,
                profile_path,
                profile_exists: true,
                standard_vectors: profile.count_for_appearance(Appearance::Standard),
                glasses_vectors: profile.count_for_appearance(Appearance::WithGlasses),
                total_vectors: profile.entries().len(),
                created_unix_secs: Some(profile.created_unix_secs()),
            };
        }

        ProfileSummary {
            username,
            uid,
            profile_path,
            profile_exists: false,
            standard_vectors: 0,
            glasses_vectors: 0,
            total_vectors: 0,
            created_unix_secs: None,
        }
    }

    fn read_journal_events(&self) -> (Vec<AuthEvent>, String) {
        let output = Command::new("journalctl")
            .args([
                "-u",
                "faceunlockd",
                "-n",
                "40",
                "--no-pager",
                "--output=short-iso",
            ])
            .output();

        let Ok(out) = output else {
            return (Vec::new(), "Unable to query journalctl.".to_string());
        };
        let raw = String::from_utf8_lossy(&out.stdout).to_string();
        let events = parse_journal_events(&raw);
        (events, raw)
    }
}

impl SystemBackend for LinuxSystemBackend {
    fn collect_snapshot(&self) -> SystemSnapshot {
        let (daemon_online, daemon_version, daemon_ping_ms) = self.ping_daemon();
        let (pam_services, active_policy, pam_timeout_ms) = self.inspect_pam_services();
        let (models_dir, models, total_models_mb) = self.inspect_models();
        let profile = self.inspect_profile();
        let (events, raw_logs) = self.read_journal_events();

        let sims: Vec<f32> = events.iter().filter_map(|e| e.similarity).collect();
        let avg_similarity = if sims.is_empty() {
            None
        } else {
            Some(sims.iter().sum::<f32>() / sims.len() as f32)
        };

        let times: Vec<u64> = events
            .iter()
            .filter(|e| e.outcome == AuthEventOutcome::Authenticated)
            .filter_map(|e| e.elapsed_ms)
            .collect();
        let avg_unlock_secs = if times.is_empty() {
            None
        } else {
            let avg_ms = times.iter().sum::<u64>() as f32 / times.len() as f32;
            Some(avg_ms / 1000.0)
        };

        let pam_so_size_kb = find_pam_so_size_kb();

        SystemSnapshot {
            daemon_online,
            daemon_version,
            daemon_ping_ms,
            active_policy,
            pam_timeout_ms,
            socket_path: self.socket_path.display().to_string(),
            pam_so_size_kb,
            models_dir,
            models,
            total_models_mb,
            pam_services,
            profile,
            events,
            avg_similarity,
            avg_unlock_secs,
            raw_logs,
        }
    }

    fn run_live_auth(
        &self,
        username: &str,
        policy: AuthPolicy,
        timeout_ms: u64,
    ) -> LiveAuthOutcome {
        let req = match AuthRequest::with_policy(username, timeout_ms, Some(policy)) {
            Ok(r) => IpcRequest::Authenticate(r),
            Err(err) => {
                return LiveAuthOutcome::Failed {
                    message: format!("Invalid auth request: {err}"),
                };
            }
        };

        let mut stream = match UnixStream::connect(&self.socket_path) {
            Ok(s) => s,
            Err(err) => {
                return LiveAuthOutcome::Failed {
                    message: format!("Cannot reach faceunlockd ({err})"),
                };
            }
        };
        let io_timeout = Duration::from_millis(timeout_ms.saturating_add(1500));
        let _ = stream.set_read_timeout(Some(io_timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

        if let Err(err) = write_message(&mut stream, &req) {
            return LiveAuthOutcome::Failed {
                message: format!("IPC send error: {err}"),
            };
        }

        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::AuthSuccess {
                similarity,
                elapsed_ms,
                ..
            }) => LiveAuthOutcome::Authenticated {
                similarity,
                elapsed_ms,
            },
            Ok(IpcResponse::AuthFailed { reason }) => LiveAuthOutcome::Failed {
                message: format_failure_reason(&reason),
            },
            Ok(other) => LiveAuthOutcome::Failed {
                message: format!("Unexpected daemon response: {other:?}"),
            },
            Err(err) => LiveAuthOutcome::Failed {
                message: format!("IPC read error: {err}"),
            },
        }
    }

    fn apply_pam_config(
        &self,
        policy: AuthPolicy,
        timeout_ms: u64,
        services: &[String],
    ) -> Result<String, String> {
        let script = self.setup_script.as_ref().ok_or_else(|| {
            "setup.sh not found next to the binary or in /usr/share/faceunlock/setup.sh."
                .to_string()
        })?;

        if services.is_empty() {
            return self.remove_all_pam();
        }

        let mode_arg = policy_to_setup_mode(policy);
        let services_csv = services.join(",");
        let out = Command::new("pkexec")
            .arg(script)
            .args([
                "--skip-install",
                "--sync-services",
                "--mode",
                mode_arg,
                "--timeout",
                &timeout_ms.to_string(),
                "--services",
                &services_csv,
                "-y",
            ])
            .output()
            .map_err(|e| format!("Failed to invoke pkexec: {e}"))?;

        if out.status.success() {
            Ok(format!(
                "Synced PAM ({}, {}ms) -> enabled: {}",
                policy_label(policy),
                timeout_ms,
                services.join(", ")
            ))
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Privileged PAM update cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn remove_all_pam(&self) -> Result<String, String> {
        let script = self.setup_script.as_ref().ok_or_else(|| {
            "setup.sh not found next to the binary or in /usr/share/faceunlock/setup.sh."
                .to_string()
        })?;

        let out = Command::new("pkexec")
            .arg(script)
            .arg("--remove-pam")
            .output()
            .map_err(|e| format!("Failed to invoke pkexec: {e}"))?;

        if out.status.success() {
            Ok("Removed pam_faceunlock.so from all PAM services.".to_string())
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "PAM removal cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn commit_enrolled_appearance(
        &self,
        username: &str,
        appearance: Appearance,
        entries: &[EnrolledEmbedding],
    ) -> Result<String, String> {
        let payload =
            encode_enrolled_batch(entries).map_err(|e| format!("Failed to encode batch: {e}"))?;
        let tmp_path = std::env::temp_dir().join(format!(
            "charo_enroll_{}_{}.bin",
            username,
            std::process::id()
        ));

        {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)
                .map_err(|e| format!("Failed to write temp batch: {e}"))?;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
            f.write_all(&payload)
                .map_err(|e| format!("Failed to write temp batch: {e}"))?;
        }

        let mut cmd = Command::new("pkexec");
        cmd.arg(&self.ctl_binary)
            .arg("import-appearance")
            .arg(username)
            .arg("--from")
            .arg(&tmp_path);
        if appearance == Appearance::WithGlasses {
            cmd.arg("--glasses");
        }

        let out = cmd
            .output()
            .map_err(|e| format!("Failed to invoke pkexec faceunlock-ctl: {e}"))?;
        let _ = fs::remove_file(&tmp_path);

        if out.status.success() {
            Ok(format!(
                "Saved {} '{}' embeddings for '{username}'.",
                entries.len(),
                appearance
            ))
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Saving enrolled face profile was cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn remove_profile(&self, username: &str, glasses_only: bool) -> Result<String, String> {
        let mut cmd = Command::new("pkexec");
        cmd.arg(&self.ctl_binary).arg("remove").arg(username);
        if glasses_only {
            cmd.arg("--glasses");
        }
        let out = cmd
            .output()
            .map_err(|e| format!("Failed to invoke pkexec faceunlock-ctl: {e}"))?;

        if out.status.success() {
            if glasses_only {
                Ok(format!(
                    "Removed 'With Glasses' appearance for '{username}'."
                ))
            } else {
                Ok(format!("Deleted enrolled face profile for '{username}'."))
            }
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Profile removal cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn restart_daemon(&self) -> Result<String, String> {
        let out = Command::new("pkexec")
            .args(["systemctl", "restart", "faceunlockd"])
            .output()
            .map_err(|e| format!("Failed to invoke pkexec systemctl: {e}"))?;

        if out.status.success() {
            Ok("Restarted faceunlockd.service.".to_string())
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Daemon restart cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }
}

pub fn policy_label(policy: AuthPolicy) -> &'static str {
    match policy {
        AuthPolicy::PassiveAndBlink => "Passive + Blink",
        AuthPolicy::Blink => "Blink Only",
        AuthPolicy::Passive => "No Blink",
    }
}

pub fn policy_to_setup_mode(policy: AuthPolicy) -> &'static str {
    match policy {
        AuthPolicy::PassiveAndBlink => "passive-and-blink",
        AuthPolicy::Blink => "blink",
        AuthPolicy::Passive => "noblink",
    }
}

fn format_failure_reason(reason: &AuthFailureReason) -> String {
    match reason {
        AuthFailureReason::Timeout => "Timed out waiting for face / blink".to_string(),
        AuthFailureReason::LowLight => "Skipped: ambient lighting too dark".to_string(),
        AuthFailureReason::SpoofDetected => "Blocked: spoof / screen artifact detected".to_string(),
        AuthFailureReason::UserNotEnrolled => "User is not enrolled yet".to_string(),
        AuthFailureReason::Unauthorized => "IPC peer rejected by SO_PEERCRED".to_string(),
        AuthFailureReason::InternalError(m) => format!("Daemon error: {m}"),
    }
}

pub fn resolve_models_dir() -> PathBuf {
    let sys = PathBuf::from(SYSTEM_MODELS_DIR);
    if sys.join("yunet.onnx").exists() {
        return sys;
    }
    let local = PathBuf::from("models");
    if local.join("yunet.onnx").exists() {
        return local;
    }
    sys
}

fn find_pam_so_size_kb() -> Option<u64> {
    for path in [
        "/usr/lib/security/pam_faceunlock.so",
        "/usr/lib/x86_64-linux-gnu/security/pam_faceunlock.so",
    ] {
        if let Ok(meta) = fs::metadata(path) {
            return Some(meta.len() / 1024);
        }
    }
    None
}

fn locate_setup_script() -> Option<PathBuf> {
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("setup.sh");
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(4) {
            let candidate = ancestor.join("setup.sh");
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    let system_script = PathBuf::from("/usr/share/faceunlock/setup.sh");
    if system_script.exists() {
        return Some(system_script);
    }
    None
}

fn locate_ctl_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("faceunlock-ctl");
        if sibling.exists() {
            return sibling;
        }
    }
    PathBuf::from("/usr/bin/faceunlock-ctl")
}

fn find_pam_faceunlock_line(path: &Path) -> Option<String> {
    let content = fs::read_to_string(path).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.contains("pam_faceunlock.so") {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn update_detected_policy(
    line: &str,
    policy_out: &mut Option<AuthPolicy>,
    timeout_out: &mut Option<u64>,
) {
    for token in line.split_whitespace() {
        if policy_out.is_none() {
            if token == "policy=passive-and-blink" || token == "policy=both" {
                *policy_out = Some(AuthPolicy::PassiveAndBlink);
            } else if token == "blink" || token == "policy=blink" {
                *policy_out = Some(AuthPolicy::Blink);
            } else if token == "noblink" || token == "policy=passive" || token == "policy=noblink" {
                *policy_out = Some(AuthPolicy::Passive);
            }
        }
        if timeout_out.is_none()
            && let Some(ms_str) = token.strip_prefix("timeout=")
            && let Ok(ms) = ms_str.parse::<u64>()
        {
            *timeout_out = Some(ms);
        }
    }
}

/// Parses recent `faceunlockd` authentication results from `journalctl --output=short-iso`.
pub fn parse_journal_events(raw: &str) -> Vec<AuthEvent> {
    let mut events = Vec::new();
    for line in raw.lines().rev() {
        let time_short = extract_time_label(line);
        if line.contains("Face authentication succeeded") {
            let policy = extract_field(line, "policy=").unwrap_or("Unknown");
            let sim = extract_field(line, "similarity=").and_then(|s| s.parse::<f32>().ok());
            let ms = extract_field(line, "elapsed_ms=").and_then(|s| s.parse::<u64>().ok());
            let metrics = match (sim, ms) {
                (Some(s), Some(m)) => format!("{s:.3} · {:.2}s", m as f32 / 1000.0),
                (Some(s), None) => format!("{s:.3}"),
                (None, Some(m)) => format!("{m}ms"),
                (None, None) => "OK".to_string(),
            };
            events.push(AuthEvent {
                title: "Face Unlock Authentication".to_string(),
                detail: format!("{time_short} · {}", humanize_policy(policy)),
                metrics,
                outcome: AuthEventOutcome::Authenticated,
                similarity: sim,
                elapsed_ms: ms,
            });
        } else if line.contains("Low-light") || line.contains("LowLight") {
            events.push(AuthEvent {
                title: "Low-Light Fallback".to_string(),
                detail: format!("{time_short} · Ambient luminance below threshold"),
                metrics: "Fallback".to_string(),
                outcome: AuthEventOutcome::LowLight,
                similarity: None,
                elapsed_ms: None,
            });
        } else if line.contains("SpoofDetected") {
            events.push(AuthEvent {
                title: "Spoof Attempt Rejected".to_string(),
                detail: format!("{time_short} · Anti-spoofing gate triggered"),
                metrics: "Blocked".to_string(),
                outcome: AuthEventOutcome::SpoofBlocked,
                similarity: None,
                elapsed_ms: None,
            });
        } else if line.contains("authentication failed") || line.contains("timed out") {
            let reason = extract_field(line, "reason=").unwrap_or("Timeout");
            events.push(AuthEvent {
                title: "Authentication Fallback".to_string(),
                detail: format!("{time_short} · {reason}"),
                metrics: "Fallback".to_string(),
                outcome: AuthEventOutcome::Fallback,
                similarity: None,
                elapsed_ms: None,
            });
        }
        if events.len() >= 12 {
            break;
        }
    }
    events
}

fn extract_time_label(line: &str) -> String {
    if let Some(first) = line.split_whitespace().next()
        && let Some((_, rest)) = first.split_once('T')
        && rest.len() >= 5
    {
        return rest[..5].to_string();
    }
    "Recent".to_string()
}

fn extract_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    rest.split_whitespace().next()
}

fn humanize_policy(raw: &str) -> &str {
    match raw {
        "PassiveAndBlink" => "Passive + Blink",
        "Blink" => "Blink Only",
        "Passive" => "No Blink (Passive)",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pam_policy_and_timeout() {
        let mut pol = None;
        let mut timeout = None;
        update_detected_policy(
            "auth sufficient pam_faceunlock.so timeout=7000 policy=passive-and-blink",
            &mut pol,
            &mut timeout,
        );
        assert_eq!(pol, Some(AuthPolicy::PassiveAndBlink));
        assert_eq!(timeout, Some(7000));
    }

    #[test]
    fn parses_journal_success_and_timeout_events() {
        let sample = "\
2026-12-16T14:48:32+07:00 host faceunlockd[894]: 2026-12-16T07:48:32Z INFO faceunlockd::authenticator: Face authentication succeeded user=\"yamada\" policy=PassiveAndBlink similarity=0.8945 elapsed_ms=1420
2026-12-16T14:50:12+07:00 host faceunlockd[894]: 2026-12-16T07:50:12Z WARN faceunlockd::authenticator: Face authentication failed reason=Timeout
";
        let events = parse_journal_events(sample);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].outcome, AuthEventOutcome::Fallback);
        assert_eq!(events[1].outcome, AuthEventOutcome::Authenticated);
        assert!((events[1].similarity.unwrap() - 0.8945).abs() < 1e-4);
        assert_eq!(events[1].elapsed_ms, Some(1420));
    }
}
