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

//! Shared-camera PipeWire capture fallback (`gst-launch-1.0 pipewiresrc`).
//!
//! When `/dev/video0` returns `EBUSY` because another application (Firefox, Chrome, OBS,
//! Cheese, etc.) is streaming through PipeWire, [`PipeWireCamera`] connects as a secondary
//! PipeWire consumer under the authenticating user's UID/runtime directory so Face Unlock
//! works seamlessly without interrupting the active application's webcam stream.

use std::ffi::CString;
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use tracing::info;

use crate::camera::CapturedFrame;
use crate::error::VisionError;
use crate::frame::Frame;
use crate::traits::FrameSource;

/// Active shared PipeWire webcam stream backed by `gst-launch-1.0 pipewiresrc`.
///
/// Automatically kills and reaps the child GStreamer pipeline on [`Drop`].
pub struct PipeWireCamera {
    child: Child,
    stdout: ChildStdout,
    width: u32,
    height: u32,
    timeout: Duration,
}

impl PipeWireCamera {
    /// Opens a shared PipeWire video stream under `username`'s user session (`/run/user/<uid>/pipewire-0`).
    ///
    /// Drops privileges to `username`'s `(uid, gid)` when invoked by the root `charoface` daemon.
    pub fn open_for_user(
        username: &str,
        width: u32,
        height: u32,
        timeout: Duration,
    ) -> Result<Self, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }

        let (uid, gid) = lookup_user_ids(username).ok_or_else(|| {
            VisionError::CameraIo(io::Error::new(
                io::ErrorKind::NotFound,
                format!("could not resolve UID/GID for PipeWire user '{username}'"),
            ))
        })?;

        let runtime_dir = PathBuf::from(format!("/run/user/{uid}"));
        let pipewire_sock = runtime_dir.join("pipewire-0");
        if !pipewire_sock.exists() {
            return Err(VisionError::CameraIo(io::Error::new(
                io::ErrorKind::NotFound,
                format!("PipeWire socket not found at {}", pipewire_sock.display()),
            )));
        }

        let caps = format!("video/x-raw,format=RGB,width={width},height={height}");
        let mut cmd = Command::new("gst-launch-1.0");
        cmd.args([
            "-q",
            "pipewiresrc",
            "do-timestamp=true",
            "!",
            "videoconvert",
            "!",
            &caps,
            "!",
            "fdsink",
            "fd=1",
        ])
        .env("XDG_RUNTIME_DIR", &runtime_dir)
        .env("PIPEWIRE_RUNTIME_DIR", &runtime_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        // Drop privileges when running as root daemon so PipeWire accepts the user session client.
        if unsafe { libc::geteuid() } == 0 {
            cmd.uid(uid).gid(gid);
        }

        let mut child = cmd.spawn().map_err(VisionError::CameraIo)?;
        let stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            VisionError::CameraIo(io::Error::other("pipewire capture stdout unavailable"))
        })?;

        info!(
            user = username,
            uid, width, height, "Opened shared PipeWire camera fallback stream"
        );

        Ok(Self {
            child,
            stdout,
            width,
            height,
            timeout,
        })
    }

    /// Captures the next RGB frame from PipeWire with the same fast luminance gate as [`crate::V4lCamera`].
    pub fn capture_frame_fast_gated(
        &mut self,
        min_luminance: f32,
    ) -> Result<CapturedFrame, VisionError> {
        let frame = self.capture_frame()?;
        let luma = frame.fast_mean_luminance();
        if luma < min_luminance {
            Ok(CapturedFrame::DarkSkipped { luminance: luma })
        } else {
            Ok(CapturedFrame::Ready {
                frame,
                luminance: luma,
            })
        }
    }
}

impl FrameSource for PipeWireCamera {
    fn capture_frame(&mut self) -> Result<Frame, VisionError> {
        let expected = (self.width as usize) * (self.height as usize) * 3;
        let mut buf = vec![0u8; expected];
        read_exact_with_timeout(&mut self.stdout, &mut buf, self.timeout)?;
        Frame::from_rgb(self.width, self.height, buf)
    }

    fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

impl Drop for PipeWireCamera {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_exact_with_timeout(
    stdout: &mut ChildStdout,
    buf: &mut [u8],
    timeout: Duration,
) -> Result<(), VisionError> {
    let deadline = Instant::now() + timeout;
    let fd = stdout.as_raw_fd();
    let mut filled = 0usize;

    while filled < buf.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err(VisionError::CameraIo(io::Error::new(
                io::ErrorKind::TimedOut,
                "timed out waiting for PipeWire frame",
            )));
        }
        let remaining_ms = (deadline - now).as_millis().min(i32::MAX as u128) as i32;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = unsafe { libc::poll(&mut pfd, 1, remaining_ms.max(1)) };
        if ready < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(VisionError::CameraIo(err));
        }
        if ready == 0 {
            return Err(VisionError::CameraIo(io::Error::new(
                io::ErrorKind::TimedOut,
                "timed out waiting for PipeWire frame",
            )));
        }

        let n = stdout.read(&mut buf[filled..])?;
        if n == 0 {
            return Err(VisionError::CameraIo(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "PipeWire capture stream closed unexpectedly",
            )));
        }
        filled += n;
    }

    Ok(())
}

fn lookup_user_ids(username: &str) -> Option<(u32, u32)> {
    let c_user = CString::new(username).ok()?;
    let mut pwd = std::mem::MaybeUninit::<libc::passwd>::zeroed();
    let mut result: *mut libc::passwd = std::ptr::null_mut();
    let mut buf = vec![0u8; 4096];

    let rc = unsafe {
        libc::getpwnam_r(
            c_user.as_ptr(),
            pwd.as_mut_ptr(),
            buf.as_mut_ptr().cast::<libc::c_char>(),
            buf.len(),
            &mut result,
        )
    };
    if rc != 0 || result.is_null() {
        return None;
    }
    let pwd = unsafe { pwd.assume_init() };
    Some((pwd.pw_uid, pwd.pw_gid))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_user_ids_resolves_root() {
        assert_eq!(lookup_user_ids("root"), Some((0, 0)));
        assert_eq!(lookup_user_ids("nonexistent_user_charo_99999"), None);
    }
}
