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

use std::path::{Path, PathBuf};
use std::time::Duration;

use tracing::{debug, info};
use v4l::buffer::Type;
use v4l::io::mmap::Stream as MmapStream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, Format, FourCC};

use crate::error::VisionError;
use crate::frame::{Frame, fast_yuyv_mean_luminance};
use crate::traits::FrameSource;

/// Outcome of [`V4lCamera::capture_frame_fast_gated`].
#[derive(Debug)]
pub enum CapturedFrame {
    /// Frame was darker than `min_luminance` (e.g. cold webcam auto-exposure ramp-up) and
    /// skipped before RGB decoding (for `YUYV`) and before any neural inference.
    DarkSkipped { luminance: f32 },
    /// Usable RGB frame that passed the fast luminance gate.
    Ready { frame: Frame, luminance: f32 },
}

/// Configuration for opening a V4L2 camera device.
#[derive(Debug, Clone)]
pub struct CameraConfig {
    /// Path to the V4L2 video device (e.g. `/dev/video0`).
    pub device_path: PathBuf,
    /// Desired capture width in pixels.
    pub width: u32,
    /// Desired capture height in pixels.
    pub height: u32,
    /// Number of initial frames to discard so webcam auto-exposure/gain stabilizes.
    pub warmup_frames: usize,
    /// Number of MMAP kernel buffers to allocate.
    pub buffer_count: u32,
    /// Optional per-frame capture timeout.
    pub timeout: Option<Duration>,
    /// Optional preferred FourCC pixel format (e.g. `*b"YUYV"` or `*b"MJPG"`).
    /// When `None`, selects `YUYV` for `<= 640x480` (zero-decode latency) and `MJPG`
    /// for higher resolutions, automatically falling back if unsupported.
    pub preferred_fourcc: Option<[u8; 4]>,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            device_path: PathBuf::from("/dev/video0"),
            width: 640,
            height: 480,
            warmup_frames: 3,
            buffer_count: 4,
            timeout: Some(Duration::from_secs(3)),
            preferred_fourcc: None,
        }
    }
}

impl CameraConfig {
    pub fn with_device(mut self, path: impl Into<PathBuf>) -> Self {
        self.device_path = path.into();
        self
    }

    pub fn with_resolution(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    pub fn with_warmup_frames(mut self, frames: usize) -> Self {
        self.warmup_frames = frames;
        self
    }

    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }
}

/// Active V4L2 webcam capture handle using zero-copy MMAP ring buffers.
pub struct V4lCamera {
    _device: Device,
    stream: MmapStream<'static>,
    format: Format,
}

impl V4lCamera {
    /// Opens the V4L2 device, negotiates pixel format & resolution, starts MMAP streaming,
    /// and discards `config.warmup_frames` frames for auto-exposure stabilization.
    pub fn open(config: &CameraConfig) -> Result<Self, VisionError> {
        let device = Device::with_path(&config.device_path)?;
        let format = negotiate_format(&device, config)?;

        info!(
            device = %config.device_path.display(),
            width = format.width,
            height = format.height,
            fourcc = %format.fourcc,
            "Opened V4L2 camera"
        );

        let mut stream =
            MmapStream::with_buffers(&device, Type::VideoCapture, config.buffer_count)?;
        if let Some(timeout) = config.timeout {
            stream.set_timeout(timeout);
        }

        let mut camera = Self {
            _device: device,
            stream,
            format,
        };

        if config.warmup_frames > 0 {
            camera.warmup(config.warmup_frames)?;
        }

        Ok(camera)
    }

    /// Convenience helper to open a V4L2 device by path with default `640x480` settings.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        let config = CameraConfig::default().with_device(path.as_ref());
        Self::open(&config)
    }

    /// Returns the negotiated FourCC pixel format code (e.g. `"YUYV"` or `"MJPG"`).
    pub fn pixel_format(&self) -> String {
        self.format.fourcc.to_string()
    }

    /// Discards `count` frames so auto-exposure and auto-white-balance converge.
    pub fn warmup(&mut self, count: usize) -> Result<(), VisionError> {
        for i in 0..count {
            let (_buf, meta) = self.stream.next()?;
            debug!(
                frame = i + 1,
                total = count,
                bytes = meta.bytesused,
                "Discarded warmup frame"
            );
        }
        Ok(())
    }

    /// Captures the next V4L2 frame with an ultra-fast luminance gate (`< 0.01 ms` on `YUYV`).
    ///
    /// For `YUYV`, samples raw luma bytes **before** RGB decoding so dark cold-start frames
    /// from a newly powered webcam sensor are dropped at near-zero CPU cost.
    pub fn capture_frame_fast_gated(
        &mut self,
        min_luminance: f32,
    ) -> Result<CapturedFrame, VisionError> {
        let (buf, meta) = self.stream.next()?;
        let valid_len = (meta.bytesused as usize).min(buf.len());
        let payload = &buf[..valid_len];

        if &self.format.fourcc.repr == b"YUYV"
            && let Some(luma) =
                fast_yuyv_mean_luminance(payload, self.format.width, self.format.height)
        {
            if luma < min_luminance {
                return Ok(CapturedFrame::DarkSkipped { luminance: luma });
            }
            let frame = Frame::from_yuyv(self.format.width, self.format.height, payload)?;
            return Ok(CapturedFrame::Ready {
                frame,
                luminance: luma,
            });
        }

        let frame = decode_v4l_buffer(
            payload,
            self.format.width,
            self.format.height,
            &self.format.fourcc,
        )?;
        let luma = frame.fast_mean_luminance();
        if luma < min_luminance {
            return Ok(CapturedFrame::DarkSkipped { luminance: luma });
        }
        Ok(CapturedFrame::Ready {
            frame,
            luminance: luma,
        })
    }

    /// Reads and discards up to `max_frames` initial dark frames until a bright frame arrives,
    /// returning how many dark frames were skipped (used by the D-Bus camera pre-warmer).
    pub fn warmup_until_bright(
        &mut self,
        min_luminance: f32,
        max_frames: usize,
    ) -> Result<usize, VisionError> {
        let mut skipped = 0usize;
        for _ in 0..max_frames {
            match self.capture_frame_fast_gated(min_luminance)? {
                CapturedFrame::DarkSkipped { .. } => skipped += 1,
                CapturedFrame::Ready { .. } => break,
            }
        }
        Ok(skipped)
    }

    /// Updates the per-frame V4L2 poll timeout on an already-open camera handle.
    pub fn set_timeout(&mut self, timeout: Duration) {
        self.stream.set_timeout(timeout);
    }
}

impl FrameSource for V4lCamera {
    fn capture_frame(&mut self) -> Result<Frame, VisionError> {
        let (buf, meta) = self.stream.next()?;
        let valid_len = (meta.bytesused as usize).min(buf.len());
        let payload = &buf[..valid_len];

        decode_v4l_buffer(
            payload,
            self.format.width,
            self.format.height,
            &self.format.fourcc,
        )
    }

    fn resolution(&self) -> (u32, u32) {
        (self.format.width, self.format.height)
    }
}

fn negotiate_format(device: &Device, config: &CameraConfig) -> Result<Format, VisionError> {
    let candidates: Vec<FourCC> = if let Some(pref) = config.preferred_fourcc {
        vec![
            FourCC::new(&pref),
            FourCC::new(b"YUYV"),
            FourCC::new(b"MJPG"),
        ]
    } else if (config.width as u64) * (config.height as u64) <= 640 * 480 {
        // At 640x480, YUYV runs at 30fps on USB2 webcams with negligible CPU decode cost.
        vec![
            FourCC::new(b"YUYV"),
            FourCC::new(b"MJPG"),
            FourCC::new(b"RGB3"),
            FourCC::new(b"BGR3"),
        ]
    } else {
        // Above 640x480, MJPG preserves 30fps over USB2 bandwidth limits.
        vec![
            FourCC::new(b"MJPG"),
            FourCC::new(b"YUYV"),
            FourCC::new(b"RGB3"),
            FourCC::new(b"BGR3"),
        ]
    };

    let mut last_format = device.format()?;
    for fourcc in candidates {
        let requested = Format::new(config.width, config.height, fourcc);
        if let Ok(actual) = device.set_format(&requested) {
            last_format = actual;
            if is_supported_fourcc(&actual.fourcc) {
                return Ok(actual);
            }
        }
    }

    if is_supported_fourcc(&last_format.fourcc) {
        Ok(last_format)
    } else {
        Err(VisionError::UnsupportedPixelFormat(
            last_format.fourcc.to_string(),
        ))
    }
}

fn is_supported_fourcc(fourcc: &FourCC) -> bool {
    matches!(&fourcc.repr, b"YUYV" | b"MJPG" | b"RGB3" | b"BGR3")
}

fn decode_v4l_buffer(
    payload: &[u8],
    width: u32,
    height: u32,
    fourcc: &FourCC,
) -> Result<Frame, VisionError> {
    match &fourcc.repr {
        b"YUYV" => Frame::from_yuyv(width, height, payload),
        b"MJPG" => Frame::from_mjpg(payload),
        b"RGB3" => {
            let expected = (width as usize) * (height as usize) * 3;
            if payload.len() < expected {
                return Err(VisionError::FrameDecode(format!(
                    "RGB3 buffer too short: expected {expected}, got {}",
                    payload.len()
                )));
            }
            Frame::from_rgb(width, height, payload[..expected].to_vec())
        }
        b"BGR3" => Frame::from_bgr(width, height, payload),
        _ => Err(VisionError::UnsupportedPixelFormat(fourcc.to_string())),
    }
}
