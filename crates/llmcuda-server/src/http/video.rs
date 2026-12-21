//! Video input, for `muse-glimmer`'s perception encoder only: decoding a
//! clip with `ffmpeg` and `ffprobe`, sampling its frames, and pairing them
//! as the encoder takes them.
//!
//! Every choice follows llama.cpp's `tools/mtmd/mtmd-helper.cpp` and
//! `mtmd-helper-video-ffmpeg.cpp` at `79513e8`, so a clip becomes the same
//! frames there and here:
//!
//! - **Probe**: `ffprobe` gives the first video stream's size, pixel
//!   aspect, rotation, frame rate, frame count and duration. The frames
//!   are taken at their displayed size: the pixel aspect applied (when it
//!   is plausible, 0.1 to 10) and a quarter turn swapping the edges.
//! - **Sampling** (`mtmd_video_config_init`, `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER`):
//!   two frames a second, at least two and at most 600 or the clip's
//!   count, rounded down to even; frame `i` of `n` is source frame
//!   `trunc(i (N - 1) / (n - 1))`.
//! - **Decoding**: every decoded frame in order (`-vsync passthrough`, or
//!   `-fps_mode` from ffmpeg 5.1), as RGB24, scaled by ffmpeg's bicubic
//!   (B 0, C 0.5) only when the displayed size is not the stored one.
//! - **Pairs**: frames `2p` and `2p + 1` are one encoder input. Before each
//!   pair the prompt says `Time: X.Xs`, the first frame's source time to a
//!   tenth of a second, and before every pair but the first
//!   `<|vid_frame_separator|>`; the whole clip sits between `<|vid_start|>`
//!   and `<|vid_end|>`.
//!
//! The clip arrives as a base64 `data:` URI and is written to a file in the
//! temporary directory for the two tools to read, removed when the request
//! has its frames. Its frames are preprocessed a pair at a time as they
//! arrive, so the decoded clip is never held whole.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use llmcuda_kernels::muse_vision::{PreprocessedMuseImage, pair_tokens, preprocess_pair};
use llmcuda_model::MuseVisionConfig;

/// The markup one video renders as before its template sees it; see
/// [`super::vision::IMAGE_MARKER`].
pub(crate) const VIDEO_MARKER: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// What a `muse-glimmer` video renders as in its template, and the tokens
/// the expansion puts around and between its pairs.
pub(crate) const MUSE_VIDEO_PAD: &str = "<|video|>";
pub(crate) const MUSE_VIDEO_START: &str = "<|vid_start|>";
pub(crate) const MUSE_VIDEO_END: &str = "<|vid_end|>";
pub(crate) const MUSE_VIDEO_SEPARATOR: &str = "<|vid_frame_separator|>";

/// Frames sampled a second.
const SAMPLE_FPS: f64 = 2.0;

/// The largest clip accepted, encoded: what a base64 body of the server's
/// request limit can carry is the real bound; this one keeps a decoded
/// payload from reaching the disk past it.
const MAX_VIDEO_BYTES: usize = 512 << 20;

/// A clip's first video stream, as `ffprobe` describes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Probe {
    /// Displayed size: the frames' size as decoded here.
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Stored size, rotated as ffmpeg rotates.
    stored_width: u32,
    stored_height: u32,
    /// Source frames a second.
    pub(crate) fps: f64,
    /// Source frames.
    pub(crate) frames: u32,
    /// Whether this ffmpeg spells `-vsync` as `-fps_mode`.
    fps_mode: bool,
}

/// The clip a request sent, still encoded.
#[derive(Debug, Clone)]
pub(crate) struct EncodedVideo {
    bytes: std::sync::Arc<[u8]>,
}

/// Decode a video `data:` URI's payload. Only `data:` URIs are accepted,
/// as for images.
pub(crate) fn decode_video_url(url: &str) -> Result<EncodedVideo, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        let scheme = url.split(':').next().unwrap_or("").to_owned();
        return Err(format!(
            "only `data:` video URLs are supported — this server does not fetch remote \
             videos (got a `{scheme}:` URL); send the clip inline as base64"
        ));
    };
    let Some((metadata, payload)) = rest.split_once(',') else {
        return Err(
            "a `data:` URL needs a comma between its media type and its payload".to_owned(),
        );
    };
    if !metadata.ends_with(";base64") {
        return Err("only base64 `data:` URLs are supported".to_owned());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|failure| format!("the video payload is not valid base64: {failure}"))?;
    if bytes.is_empty() {
        return Err("the video payload is empty".to_owned());
    }
    if bytes.len() > MAX_VIDEO_BYTES {
        return Err(format!(
            "the video is {} MiB, over the {} MiB limit",
            bytes.len() >> 20,
            MAX_VIDEO_BYTES >> 20
        ));
    }
    Ok(EncodedVideo {
        bytes: bytes.into(),
    })
}

/// The clip written out for ffmpeg, removed when dropped.
struct ClipFile(PathBuf);

impl ClipFile {
    fn write(bytes: &[u8]) -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "llmcuda-video-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("the video could not be staged for decoding: {e}"))?;
        let clip = Self(path);
        file.write_all(bytes)
            .map_err(|e| format!("the video could not be staged for decoding: {e}"))?;
        Ok(clip)
    }
}

impl Drop for ClipFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn tool_failed(tool: &str, e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        format!("video input needs `{tool}` on the server's PATH, and it is not there")
    } else {
        format!("`{tool}` could not be run: {e}")
    }
}

/// `"30000/1001"` or `"25"` as a number; zero when it is neither.
fn rational(text: &str) -> f64 {
    match text.split_once('/') {
        Some((n, d)) => {
            let (n, d) = (
                n.parse::<f64>().unwrap_or(0.0),
                d.parse::<f64>().unwrap_or(0.0),
            );
            if d > 0.0 { n / d } else { 0.0 }
        }
        None => text.parse().unwrap_or(0.0),
    }
}

/// Whether ffmpeg of this version takes `-fps_mode` (5.1 on); a git build
/// (`N-...`) does. llama.cpp's `ffmpeg_has_fps_mode`.
fn has_fps_mode(version: &str) -> bool {
    let version = version.strip_prefix('n').unwrap_or(version);
    if version.starts_with('N') {
        return true;
    }
    let mut parts = version
        .split(|c: char| !c.is_ascii_digit())
        .map(|p| p.parse::<u32>().ok());
    match (parts.next().flatten(), parts.next().flatten()) {
        (Some(major), minor) => (major, minor.unwrap_or(0)) >= (5, 1),
        _ => true,
    }
}

/// Read `ffprobe`'s `key=value` lines into a [`Probe`].
fn parse_probe(text: &str) -> Result<Probe, String> {
    let (mut width, mut height, mut fps) = (0u32, 0u32, 0f64);
    let (mut frames, mut duration) = (None::<u32>, None::<f64>);
    let (mut sar, mut rotation, mut fps_mode) = (1.0f64, 0i32, true);
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim();
        match key.trim() {
            "width" => width = value.parse().unwrap_or(0),
            "height" => height = value.parse().unwrap_or(0),
            "r_frame_rate" => fps = rational(value),
            "nb_frames" => frames = value.parse().ok(),
            "duration" => duration = value.parse().ok(),
            "sample_aspect_ratio" => {
                sar = match value.split_once(':') {
                    Some((n, d)) => match (n.parse::<f64>(), d.parse::<f64>()) {
                        (Ok(n), Ok(d)) if d > 0.0 => n / d,
                        _ => 1.0,
                    },
                    None => 1.0,
                }
            }
            "rotation" | "TAG:rotate" => rotation = value.parse().unwrap_or(0),
            "version" => fps_mode = has_fps_mode(value),
            _ => {}
        }
    }
    let (mut stored_width, mut stored_height) = (width, height);
    if (0.1..=10.0).contains(&sar) {
        width = (f64::from(width) * sar).round_ties_even() as u32;
    }
    if rotation % 180 == 90 || rotation % 180 == -90 {
        std::mem::swap(&mut width, &mut height);
        std::mem::swap(&mut stored_width, &mut stored_height);
    }
    if width == 0 || height == 0 || fps <= 0.0 {
        return Err("the video has no video stream ffprobe can read".to_owned());
    }
    // A container that omits the count still gives the duration.
    let frames = match (frames, duration) {
        (Some(n), _) if n > 0 => n,
        (_, Some(d)) if d > 0.0 => (d * fps).round_ties_even() as u32,
        _ => 0,
    };
    if frames == 0 {
        return Err(
            "the video's length is unknown: it has neither a frame count nor a \
                    duration"
                .to_owned(),
        );
    }
    Ok(Probe {
        width,
        height,
        stored_width,
        stored_height,
        fps,
        frames,
        fps_mode,
    })
}

fn probe(path: &Path) -> Result<Probe, String> {
    // The whole stream rather than llama.cpp's `-show_entries` list, whose
    // `stream_side_data` section ffprobe before 5.0 does not know: it
    // refuses the list, and with it the clip. Every version prints these
    // keys, the rotation as side data or, before that, the `rotate` tag.
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-show_program_version",
            "-show_streams",
            "-select_streams",
            "v:0",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| tool_failed("ffprobe", &e))?;
    if !output.status.success() {
        return Err("ffprobe could not read the video".to_owned());
    }
    parse_probe(&String::from_utf8_lossy(&output.stdout))
}

/// The source frames sampled from a clip of `frames` at `fps`, at most
/// `max_frames` of them: `mtmd_video_config_init` and
/// `mtmd_helper_video_seq::configure` for `muse-glimmer`.
pub(crate) fn sample(frames: u32, fps: f64, max_frames: u32) -> Vec<u32> {
    let (src_n, max_frames) = (frames as i64, max_frames as i64);
    let mut n = (src_n as f64 * SAMPLE_FPS / fps) as i64;
    n = n.max(2).min(max_frames.min(src_n));
    n = (n / 2 * 2).max(2);
    let step = if n > 1 && src_n > 1 {
        (src_n - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    (0..n).map(|i| (i as f64 * step) as u32).collect()
}

/// What goes before pair `p` whose first frame is source frame `frame`.
pub(crate) fn stamp(p: usize, frame: u32, fps: f64) -> String {
    let at = f64::from(frame) / fps;
    if p == 0 {
        format!("Time: {at:.1}s")
    } else {
        format!("{MUSE_VIDEO_SEPARATOR}Time: {at:.1}s")
    }
}

/// A clip's plan, without decoding a frame: what `count_tokens` needs.
pub(crate) struct Plan {
    pub(crate) probe: Probe,
    /// Source frame of each sampled frame.
    pub(crate) picks: Vec<u32>,
}

impl Plan {
    pub(crate) fn of(cfg: &MuseVisionConfig, video: &EncodedVideo) -> Result<Self, String> {
        let clip = ClipFile::write(&video.bytes)?;
        let probe = probe(&clip.0)?;
        let picks = sample(probe.frames, probe.fps, cfg.video_max_frames);
        Ok(Self { probe, picks })
    }

    /// Pairs of frames.
    pub(crate) fn pairs(&self) -> usize {
        self.picks.len() / 2
    }

    /// Tokens of each pair's rows.
    pub(crate) fn pair_tokens(&self, cfg: &MuseVisionConfig) -> usize {
        pair_tokens(cfg, self.probe.width, self.probe.height)
    }

    /// The text before pair `p`.
    pub(crate) fn stamp(&self, p: usize) -> String {
        stamp(p, self.picks[2 * p], self.probe.fps)
    }
}

/// One encoder input of a clip: the text before it and its two frames.
pub(crate) struct Pair {
    pub(crate) stamp: String,
    pub(crate) image: PreprocessedMuseImage,
}

/// Decode a clip into its pairs, each preprocessed as it completes.
pub(crate) fn decode(cfg: &MuseVisionConfig, video: &EncodedVideo) -> Result<Vec<Pair>, String> {
    let clip = ClipFile::write(&video.bytes)?;
    let probe = probe(&clip.0)?;
    let picks = sample(probe.frames, probe.fps, cfg.video_max_frames);
    let (w, h) = (probe.width, probe.height);
    let mut command = Command::new("ffmpeg");
    command.args(["-nostdin", "-i"]).arg(&clip.0);
    if (w, h) != (probe.stored_width, probe.stored_height) {
        command.args([
            "-vf",
            &format!(
                "format=rgb24,scale={w}:{h}:flags=bicubic+accurate_rnd+full_chroma_int:\
                 param0=0:param1=0.5"
            ),
        ]);
    }
    command
        .args([
            if probe.fps_mode {
                "-fps_mode"
            } else {
                "-vsync"
            },
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
            "-loglevel",
            "error",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = command.spawn().map_err(|e| tool_failed("ffmpeg", &e))?;
    let mut stdout = child.stdout.take().expect("piped");
    let frame_bytes = w as usize * h as usize * 3;
    let (mut frame, mut held) = (vec![0u8; frame_bytes], Vec::new());
    let mut pairs = Vec::with_capacity(picks.len() / 2);
    let mut source = 0u32;
    let mut read = |frame: &mut [u8]| match stdout.read_exact(frame) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(format!("ffmpeg's frames could not be read: {e}")),
    };
    let mut have = false;
    let result = (|| {
        for (i, &want) in picks.iter().enumerate() {
            // A repeated pick reuses the frame already read.
            while !have || source <= want {
                if !read(&mut frame)? {
                    return Err(format!(
                        "the video ended at frame {source} of the {} it declares",
                        probe.frames
                    ));
                }
                have = true;
                source += 1;
            }
            if i % 2 == 0 {
                held.clone_from(&frame);
            } else {
                let p = i / 2;
                let image = preprocess_pair(cfg, &held, &frame, w, h)
                    .map_err(|e| format!("frame pair {p}: {e}"))?;
                pairs.push(Pair {
                    stamp: stamp(p, picks[2 * p], probe.fps),
                    image,
                });
            }
        }
        Ok(())
    })();
    let _ = child.kill();
    let _ = child.wait();
    result.map(|()| pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_is_llama_cpp_s() {
        // Ten seconds at 30 fps: 20 frames, the last the clip's last.
        let picks = sample(300, 30.0, 600);
        assert_eq!(picks.len(), 20);
        assert_eq!(picks[0], 0);
        assert_eq!(picks[1], (299.0f64 / 19.0) as u32);
        assert_eq!(picks[19], 299);
        // Short: never under two, never more than the clip has, even.
        assert_eq!(sample(1, 30.0, 600), vec![0, 0]);
        // Seven frames at two a second: six, a step of 1.2 truncated.
        assert_eq!(sample(7, 2.0, 600), vec![0, 1, 2, 3, 4, 6]);
        // Long: the ceiling.
        assert_eq!(sample(100_000, 25.0, 600).len(), 600);
    }

    #[test]
    fn stamps_are_tenths_of_seconds() {
        assert_eq!(stamp(0, 0, 30.0), "Time: 0.0s");
        assert_eq!(stamp(1, 15, 30.0), "<|vid_frame_separator|>Time: 0.5s");
        assert_eq!(
            stamp(3, 1001, 30_000.0 / 1001.0),
            "<|vid_frame_separator|>Time: 33.4s"
        );
    }

    #[test]
    fn a_probe_reads_aspect_rotation_and_a_missing_count() {
        let probe = parse_probe(
            "version=4.4.2-0ubuntu0.22.04.1\nwidth=720\nheight=576\n\
             sample_aspect_ratio=16:15\nr_frame_rate=25/1\nnb_frames=N/A\nduration=4.000000\n",
        )
        .expect("parses");
        assert_eq!((probe.width, probe.height), (768, 576));
        assert_eq!((probe.stored_width, probe.stored_height), (720, 576));
        assert_eq!(probe.frames, 100);
        assert!(!probe.fps_mode);
        let rotated = parse_probe(
            "width=1920\nheight=1080\nr_frame_rate=30000/1001\nnb_frames=90\nrotation=-90\n",
        )
        .expect("parses");
        assert_eq!((rotated.width, rotated.height), (1080, 1920));
        // ffmpeg 4's `-show_streams` names the rotation as a tag.
        let tagged = parse_probe(
            "width=1920\nheight=1080\nr_frame_rate=30/1\nnb_frames=90\nTAG:rotate=90\n",
        )
        .expect("parses");
        assert_eq!((tagged.width, tagged.height), (1080, 1920));
        assert!(parse_probe("width=0\nheight=0\n").is_err());
        assert!(has_fps_mode("n6.1") && has_fps_mode("5.1.2") && !has_fps_mode("5.0"));
    }
}
