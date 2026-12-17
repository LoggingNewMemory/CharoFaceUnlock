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

//! Linux system integration layer for `charoface-gui`: live `charoface` IPC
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
    AuthFailureReason, AuthPolicy, AuthRequest, BinaryFileProfileStore, DEFAULT_SOCKET_PATH,
    DEFAULT_USERS_DIR, EnrolledEmbedding, IpcRequest, IpcResponse, LowLightAssistMode,
    ProfileStore, encode_enrolled_batch, read_message, write_message,
};

const SYSTEM_MODELS_DIR: &str = "/usr/share/faceunlock/models";

/// Current state of a single Linux-PAM integration slot.
#[derive(Debug, Clone)]
pub struct PamServiceEntry {
    pub id: String,
    pub display_name: String,
    pub subtitle: String,
    pub available: bool,
    pub enabled: bool,
}

/// Snapshot of local profile enrollment metadata queried via `SO_PEERCRED`-verified IPC.
#[derive(Debug, Clone)]
pub struct ProfileSummary {
    pub username: String,
    pub profile_exists: bool,
}

/// Complete read-only snapshot rendered by the GUI.
#[derive(Debug, Clone)]
pub struct SystemSnapshot {
    pub daemon_online: bool,
    pub daemon_version: Option<String>,
    pub active_policy: AuthPolicy,
    pub low_light_mode: LowLightAssistMode,
    pub pam_timeout_ms: u64,
    pub pam_so_size_kb: Option<u64>,
    pub models_dir: PathBuf,
    pub pam_services: Vec<PamServiceEntry>,
    pub profile: ProfileSummary,
}

/// Result returned from a live `IpcRequest::Authenticate` call.
#[derive(Debug, Clone)]
pub enum LiveAuthOutcome {
    Authenticated { elapsed_ms: u64 },
    Failed { message: String },
}

/// Result returned from a background system action.
#[derive(Debug, Clone)]
pub enum ActionResult {
    Snapshot(Box<SystemSnapshot>),
    LiveAuth(LiveAuthOutcome),
    EnrollAuthorized {
        mode: faceunlock_vision::EnrollmentMode,
        result: Result<[u8; 32], String>,
    },
    LowLightModeUpdated(Result<LowLightAssistMode, String>),
    CommandFeedback(Result<String, String>),
    ScreenLockChanged(bool),
}

/// Contract for querying and controlling the local CharoFaceUnlock installation.
pub trait SystemBackend: Send + Sync {
    fn collect_snapshot(&self) -> SystemSnapshot;
    fn run_live_auth(&self, username: &str, policy: AuthPolicy, timeout_ms: u64)
    -> LiveAuthOutcome;
    fn authorize_enrollment(&self, username: &str) -> Result<[u8; 32], String>;
    fn set_low_light_mode(&self, mode: LowLightAssistMode) -> Result<LowLightAssistMode, String>;
    fn apply_pam_config(
        &self,
        policy: AuthPolicy,
        timeout_ms: u64,
        services: &[String],
    ) -> Result<String, String>;
    fn remove_all_pam(&self) -> Result<String, String>;
    fn commit_enrolled_entries(
        &self,
        username: &str,
        entries: &[EnrolledEmbedding],
        replace_all: bool,
        token: Option<[u8; 32]>,
    ) -> Result<String, String>;
    fn remove_profile(&self, username: &str, glasses_only: bool) -> Result<String, String>;
    fn restart_daemon(&self) -> Result<String, String>;
}

/// Production Linux implementation talking to `charoface`, `/etc/pam.d/*`, and `journalctl`.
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

    fn ping_daemon(&self) -> (bool, Option<String>) {
        let Ok(mut stream) = UnixStream::connect(&self.socket_path) else {
            return (false, None);
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(800)));
        if write_message(&mut stream, &IpcRequest::Ping).is_err() {
            return (false, None);
        }
        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::Pong { version }) => (true, Some(version)),
            _ => (false, None),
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
                username, enrolled, ..
            } => Some(ProfileSummary {
                username,
                profile_exists: enrolled,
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
            "Unlocks your screen automatically without pressing Unlock".to_string()
        } else {
            "Unlocks your screen when waking up".to_string()
        };

        let entries = vec![
            PamServiceEntry {
                id: "kde".to_string(),
                display_name: "Lock Screen".to_string(),
                subtitle: kde_sub,
                available: kde_available,
                enabled: kde_enabled,
            },
            PamServiceEntry {
                id: "polkit-1".to_string(),
                display_name: "Administrator Prompts".to_string(),
                subtitle: "Approve system settings and app installs with your face".to_string(),
                available: self.service_available("polkit-1"),
                enabled: polkit_line.is_some(),
            },
            PamServiceEntry {
                id: dm_id.to_string(),
                display_name: "Login Screen".to_string(),
                subtitle: "Sign in at startup — press Enter to scan your face".to_string(),
                available: dm_available,
                enabled: dm_line.is_some(),
            },
            PamServiceEntry {
                id: "sudo".to_string(),
                display_name: "Terminal (sudo)".to_string(),
                subtitle: "Verify administrator commands in the terminal".to_string(),
                available: self.service_available("sudo"),
                enabled: sudo_line.is_some(),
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

    fn set_face_auth_suppressed(&self, username: &str, duration_secs: u64) {
        let Ok(mut stream) = UnixStream::connect(&self.socket_path) else {
            return;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
        let req = IpcRequest::SuppressFaceAuth {
            username: username.to_owned(),
            duration_secs,
        };
        if write_message(&mut stream, &req).is_ok() {
            let _ = read_message::<_, IpcResponse>(&mut stream);
        }
    }

    fn password_only_guard<'a>(&'a self, username: &'a str) -> PasswordOnlyGuard<'a> {
        self.set_face_auth_suppressed(username, 120);
        PasswordOnlyGuard {
            backend: self,
            username,
        }
    }

    fn query_low_light_mode_ipc(&self) -> LowLightAssistMode {
        let Ok(mut stream) = UnixStream::connect(&self.socket_path) else {
            return LowLightAssistMode::Auto;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
        if write_message(&mut stream, &IpcRequest::GetLowLightConfig).is_err() {
            return LowLightAssistMode::Auto;
        }
        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::LowLightConfig { mode, .. }) => mode,
            _ => LowLightAssistMode::Auto,
        }
    }

    fn inspect_profile(&self) -> ProfileSummary {
        let username = std::env::var("USER").unwrap_or_else(|_| "user".to_string());

        // 1. Prefer live `SO_PEERCRED`-verified IPC query to `charoface` (works as non-root UID 1000).
        if let Some(info) = self.query_profile_info_ipc(&username) {
            return info;
        }

        // 2. Fallback to direct file read (works when running as root or with custom local dir).
        let store = BinaryFileProfileStore::new(DEFAULT_USERS_DIR);
        if store.load(&username).is_ok() {
            return ProfileSummary {
                username,
                profile_exists: true,
            };
        }

        ProfileSummary {
            username,
            profile_exists: false,
        }
    }
}

impl SystemBackend for LinuxSystemBackend {
    fn collect_snapshot(&self) -> SystemSnapshot {
        let (daemon_online, daemon_version) = self.ping_daemon();
        let low_light_mode = if daemon_online {
            self.query_low_light_mode_ipc()
        } else {
            LowLightAssistMode::Auto
        };
        let (pam_services, active_policy, pam_timeout_ms) = self.inspect_pam_services();
        let models_dir = resolve_models_dir();
        let profile = self.inspect_profile();

        let pam_so_size_kb = find_pam_so_size_kb();

        SystemSnapshot {
            daemon_online,
            daemon_version,
            active_policy,
            low_light_mode,
            pam_timeout_ms,
            pam_so_size_kb,
            models_dir,
            pam_services,
            profile,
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
            Err(_) => {
                return LiveAuthOutcome::Failed {
                    message:
                        "Background service is not running. Start or restart it in System Service."
                            .to_string(),
                };
            }
        };
        let io_timeout = Duration::from_millis(timeout_ms.saturating_add(1500));
        let _ = stream.set_read_timeout(Some(io_timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

        if write_message(&mut stream, &req).is_err() {
            return LiveAuthOutcome::Failed {
                message: "Could not communicate with the background service.".to_string(),
            };
        }

        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::AuthSuccess { elapsed_ms, .. }) => {
                LiveAuthOutcome::Authenticated { elapsed_ms }
            }
            Ok(IpcResponse::AuthFailed { reason }) => LiveAuthOutcome::Failed {
                message: format_failure_reason(&reason),
            },
            Ok(_) => LiveAuthOutcome::Failed {
                message: "Unexpected response from the background service.".to_string(),
            },
            Err(_) => LiveAuthOutcome::Failed {
                message: "Lost connection to the background service.".to_string(),
            },
        }
    }

    fn authorize_enrollment(&self, username: &str) -> Result<[u8; 32], String> {
        // Require password entry (never face unlock) before starting face setup / re-enrollment.
        let _pw_guard = self.password_only_guard(username);
        let out = Command::new("pkexec")
            .arg(&self.ctl_binary)
            .arg("authorize-enroll")
            .arg(username)
            .output()
            .map_err(|e| format!("Failed to request administrator permission: {e}"))?;
        drop(_pw_guard);

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(if stderr.is_empty() {
                "Password verification was cancelled.".to_string()
            } else {
                stderr
            });
        }

        let hex = String::from_utf8_lossy(&out.stdout).trim().to_string();
        parse_hex_token(&hex).ok_or_else(|| {
            "Could not verify authorization with the background service. Make sure it is running."
                .to_string()
        })
    }

    fn set_low_light_mode(&self, mode: LowLightAssistMode) -> Result<LowLightAssistMode, String> {
        let mut stream = UnixStream::connect(&self.socket_path).map_err(|_| {
            "Background service is not running. Start it in System Service.".to_string()
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        write_message(&mut stream, &IpcRequest::SetLowLightMode { mode })
            .map_err(|_| "Could not update low-light setting.".to_string())?;
        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::LowLightConfig { mode, .. }) => Ok(mode),
            _ => Err("Background service rejected low-light setting.".to_string()),
        }
    }

    fn apply_pam_config(
        &self,
        policy: AuthPolicy,
        timeout_ms: u64,
        services: &[String],
    ) -> Result<String, String> {
        let script = self.setup_script.as_ref().ok_or_else(|| {
            "Setup helper script not found. Reinstall Charo Face Unlock to restore it.".to_string()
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
            .map_err(|e| format!("Failed to request administrator permission: {e}"))?;

        if out.status.success() {
            Ok(format!("Settings saved ({}).", policy_label(policy)))
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Saving settings was cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn remove_all_pam(&self) -> Result<String, String> {
        let script = self.setup_script.as_ref().ok_or_else(|| {
            "Setup helper script not found. Reinstall Charo Face Unlock to restore it.".to_string()
        })?;

        let out = Command::new("pkexec")
            .arg(script)
            .arg("--remove-pam")
            .output()
            .map_err(|e| format!("Failed to request administrator permission: {e}"))?;

        if out.status.success() {
            Ok("Face unlock has been disabled for all sign-in prompts.".to_string())
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Action cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn commit_enrolled_entries(
        &self,
        username: &str,
        entries: &[EnrolledEmbedding],
        replace_all: bool,
        token: Option<[u8; 32]>,
    ) -> Result<String, String> {
        // Fast path: commit directly via daemon using the single-use password-authorized token
        // so the user does not have to type their password a second time.
        if let Some(tok) = token
            && let Ok(mut stream) = UnixStream::connect(&self.socket_path)
        {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let req = IpcRequest::CommitEnrollment {
                username: username.to_owned(),
                token: tok,
                entries: entries.to_vec(),
                replace_all,
            };
            if write_message(&mut stream, &req).is_ok()
                && matches!(
                    read_message::<_, IpcResponse>(&mut stream),
                    Ok(IpcResponse::Ack)
                )
            {
                return Ok("Face data saved".to_string());
            }
        }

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

        // Require password entry (never face unlock) when saving or re-enrolling face data.
        let _pw_guard = self.password_only_guard(username);

        let mut cmd = Command::new("pkexec");
        cmd.arg(&self.ctl_binary)
            .arg("import-appearance")
            .arg(username)
            .arg("--from")
            .arg(&tmp_path);
        if replace_all {
            cmd.arg("--replace");
        }
        let out = cmd
            .output()
            .map_err(|e| format!("Failed to request administrator permission: {e}"))?;
        let _ = fs::remove_file(&tmp_path);
        drop(_pw_guard);

        if out.status.success() {
            Ok("Face data saved".to_string())
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Saving face data was cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn remove_profile(&self, username: &str, glasses_only: bool) -> Result<String, String> {
        // Require password entry (never face unlock) when deleting face data.
        let _pw_guard = self.password_only_guard(username);

        let mut cmd = Command::new("pkexec");
        cmd.arg(&self.ctl_binary).arg("remove").arg(username);
        if glasses_only {
            cmd.arg("--glasses");
        }
        let out = cmd
            .output()
            .map_err(|e| format!("Failed to request administrator permission: {e}"))?;
        drop(_pw_guard);

        if out.status.success() {
            if glasses_only {
                Ok("Glasses face data removed.".to_string())
            } else {
                Ok("Saved face data has been removed.".to_string())
            }
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Removing face data was cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }

    fn restart_daemon(&self) -> Result<String, String> {
        let out = Command::new("pkexec")
            .args(["systemctl", "restart", "charoface"])
            .output()
            .map_err(|e| format!("Failed to request administrator permission: {e}"))?;

        if out.status.success() {
            Ok("Background service restarted.".to_string())
        } else {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(if stderr.is_empty() {
                "Restarting background service was cancelled or failed.".to_string()
            } else {
                stderr
            })
        }
    }
}

/// RAII guard that temporarily suppresses face unlock for `username` on `charoface`
/// so Polkit mandates password authentication, and always clears suppression on drop.
struct PasswordOnlyGuard<'a> {
    backend: &'a LinuxSystemBackend,
    username: &'a str,
}

impl Drop for PasswordOnlyGuard<'_> {
    fn drop(&mut self) {
        self.backend.set_face_auth_suppressed(self.username, 0);
    }
}

fn parse_hex_token(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = (bytes[2 * i] as char).to_digit(16)?;
        let lo = (bytes[2 * i + 1] as char).to_digit(16)?;
        out[i] = ((hi << 4) | lo) as u8;
    }
    Some(out)
}

pub fn policy_label(policy: AuthPolicy) -> &'static str {
    match policy {
        AuthPolicy::PassiveAndBlink => "Anti-Spoof + Blink",
        AuthPolicy::Blink => "Blink to Unlock",
        AuthPolicy::Passive => "Fast Hands-Free",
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
        AuthFailureReason::Timeout => "Could not recognize your face in time.".to_string(),
        AuthFailureReason::LowLight => "Lighting is too dark for face unlock.".to_string(),
        AuthFailureReason::SpoofDetected => {
            "Verification failed — please look directly at the camera.".to_string()
        }
        AuthFailureReason::UserNotEnrolled => {
            "No face data found. Set up your face in Face Profile first.".to_string()
        }
        AuthFailureReason::FaceAuthSuppressed => {
            "Password authentication is required for this action.".to_string()
        }
        AuthFailureReason::Unauthorized => {
            "Permission denied by the background service.".to_string()
        }
        AuthFailureReason::InternalError(m) => format!("Something went wrong: {m}"),
        AuthFailureReason::CameraBusy => {
            "Your camera is currently in use by another app.".to_string()
        }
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
}
