//! Video input, for a model whose projector takes it ([`VideoInput`]):
//! decoding a clip with `ffmpeg` and `ffprobe`, sampling its frames, and
//! pairing them as the encoder takes them.
//!
//! Every choice follows llama.cpp's `tools/mtmd/mtmd-helper.cpp` and
//! `mtmd-helper-video-ffmpeg.cpp` at `79513e8`, so a clip becomes the same
//! frames there and here:
//!
//! - **Probe**: `ffprobe` gives the first video stream's size, pixel
//!   aspect, rotation, frame rate and frame count. A container without a
//!   count has its packets counted (there llama.cpp goes by the duration,
//!   which is a frame off now and then, and which Matroska, WebM and FLV do
//!   not give their streams). The frames are taken at their displayed size: the pixel aspect applied (when it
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
//! The clip is a file by now ([`super::media`]), for the two tools to read.
//! `ffmpeg` drops the frames that are not sampled before it converts any, so
//! only the sampled ones cross the pipe, and they are preprocessed a pair at a
//! time as they arrive: the decoded clip is never held whole.
//!
//! **A clip is somebody else's file**, and some of what `ffmpeg` calls a
//! format is a list of other files for it to open: a playlist, a `concat`
//! script. Only containers that hold their own pictures are read
//! ([`FORMATS`]), and no protocol but the file's.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

use base64::Engine as _;
use llmcuda_engine::models::images::{PreprocessedImage, VideoInput};

use super::media::{Kind, MOST_INLINE, Named, Source, Staged, payload};
use super::vision::{EncodedImage, MAX_DECODED_PIXELS};

/// The markup one video renders as before its template sees it; see
/// [`super::vision::IMAGE_MARKER`].
pub(crate) const VIDEO_MARKER: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// Frames sampled a second.
const SAMPLE_FPS: f64 = 2.0;

/// What a clip may be, as `ffmpeg` names its demuxers. None of them opens a
/// file other than the one it is given.
const FORMATS: &str = "mov,matroska,avi,mpegts,mpeg,mpegvideo,m4v,flv,ogg,asf,gif,apng,h264,hevc,\
                       av1,obu,ivf,nut,mxf,dv,rm,yuv4mpegpipe";

/// The options either tool opens a clip with.
const GUARDED: [&str; 4] = ["-format_whitelist", FORMATS, "-protocol_whitelist", "file"];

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
    /// Source frames; zero where the container does not say.
    pub(crate) frames: u32,
    /// Whether this ffmpeg spells `-vsync` as `-fps_mode`.
    fps_mode: bool,
}

/// The clip a request sent, still encoded.
#[derive(Debug, Clone)]
pub(crate) struct EncodedVideo {
    file: Arc<Staged>,
}

impl EncodedVideo {
    pub(crate) fn new(file: Arc<Staged>) -> Self {
        Self { file }
    }

    #[cfg(test)]
    pub(crate) fn file(&self) -> &Staged {
        &self.file
    }
}

/// Read a video URL: a `data:` URI, or one to be fetched. Either way the clip
/// is a file only once it was brought in.
pub(crate) fn decode_video_url(url: &str) -> Result<EncodedImage, String> {
    if let Some(named) = Named::by_url(url, Kind::Video) {
        return Ok(EncodedImage::named(named));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload(url, Kind::Video)?.trim())
        .map_err(|failure| format!("the video payload is not valid base64: {failure}"))?;
    if bytes.is_empty() {
        return Err("the video payload is empty".to_owned());
    }
    if bytes.len() > MOST_INLINE {
        return Err(format!(
            "the video is over the {} MB one may be inside a request; upload it to /v1/files \
             and name its id",
            MOST_INLINE / 1_000_000
        ));
    }
    Ok(EncodedImage::named(Named {
        kind: Kind::Video,
        source: Source::Clip(bytes.into()),
    }))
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
    let mut frames = 0u32;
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
            "nb_frames" => frames = value.parse().unwrap_or(0),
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
    if u64::from(width) * u64::from(height) > MAX_DECODED_PIXELS {
        return Err(format!(
            "the video's frames are {width}x{height}, over the {MAX_DECODED_PIXELS} pixel limit"
        ));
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
        .args(["-v", "quiet"])
        .args(GUARDED)
        .args([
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
    let mut probe = parse_probe(&String::from_utf8_lossy(&output.stdout))?;
    if probe.frames == 0 {
        count(path, &mut probe)?;
    }
    Ok(probe)
}

/// The frames of a clip whose container does not say how many it has, and
/// their rate: its packets are read, and nothing is decoded.
fn count(path: &Path, probe: &mut Probe) -> Result<(), String> {
    let output = Command::new("ffprobe")
        .args(["-v", "quiet"])
        .args(GUARDED)
        .args(["-select_streams", "v:0"])
        .args(["-show_entries", "packet=pts_time", "-of", "csv=p=0"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| tool_failed("ffprobe", &e))?;
    (probe.frames, probe.fps) = counted(&String::from_utf8_lossy(&output.stdout), probe.fps);
    if probe.frames == 0 {
        return Err("the video has no frames".to_owned());
    }
    Ok(())
}

/// How many packets `times` lists, one a line, and the rate they come at.
/// That is `declared`, unless it is not even near: such a container may
/// declare its clock's rate instead, a thousand a second.
fn counted(times: &str, declared: f64) -> (u32, f64) {
    let (mut frames, mut first, mut last) = (0u32, f64::INFINITY, f64::NEG_INFINITY);
    for line in times.lines().filter(|line| !line.trim().is_empty()) {
        frames += 1;
        // Some have no time.
        if let Ok(at) = line.trim().trim_end_matches(',').parse::<f64>() {
            (first, last) = (first.min(at), last.max(at));
        }
    }
    let measured = f64::from(frames.saturating_sub(1)) / (last - first);
    let known = measured.is_finite() && measured > 0.0;
    if known && (declared / measured - 1.0).abs() > 0.02 {
        (frames, measured)
    } else {
        (frames, declared)
    }
}

/// Whether the file at `path` is a clip that can be shown to a model.
pub(super) fn check(path: &Path) -> Result<(), String> {
    probe(path).map(|_| ())
}

/// The source frames sampled from a clip of `frames` at `fps`, at most
/// `max_frames` of them: `mtmd_video_config_init` and
/// `mtmd_helper_video_seq::configure`, as they pair frames.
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
pub(crate) fn stamp(separator: &str, p: usize, frame: u32, fps: f64) -> String {
    let at = f64::from(frame) / fps;
    if p == 0 {
        format!("Time: {at:.1}s")
    } else {
        format!("{separator}Time: {at:.1}s")
    }
}

/// A clip's plan, without decoding a frame: what `count_tokens` needs.
pub(crate) struct Plan {
    pub(crate) probe: Probe,
    /// Source frame of each sampled frame.
    pub(crate) picks: Vec<u32>,
    separator: &'static str,
}

impl Plan {
    pub(crate) fn of(input: &dyn VideoInput, video: &EncodedVideo) -> Result<Self, String> {
        let probe = probe(video.file.path())?;
        let picks = sample(probe.frames, probe.fps, input.max_frames());
        Ok(Self {
            probe,
            picks,
            separator: input.markup().separator,
        })
    }

    /// Pairs of frames.
    pub(crate) fn pairs(&self) -> usize {
        self.picks.len() / 2
    }

    /// Tokens of each pair's rows.
    pub(crate) fn pair_tokens(&self, input: &dyn VideoInput) -> usize {
        input.pair_tokens(self.probe.width, self.probe.height)
    }

    /// The text before pair `p`.
    pub(crate) fn stamp(&self, p: usize) -> String {
        stamp(self.separator, p, self.picks[2 * p], self.probe.fps)
    }
}

/// One encoder input of a clip: the text before it and its two frames.
pub(crate) struct Pair {
    pub(crate) stamp: String,
    pub(crate) image: PreprocessedImage,
}

/// The filter that passes on the source frames of `picks` alone, each once,
/// however often it was picked.
fn select(picks: &[u32]) -> String {
    let mut frames = picks.to_vec();
    frames.dedup();
    let frames: Vec<String> = frames.iter().map(|n| format!("eq(n,{n})")).collect();
    format!("select='{}'", frames.join("+"))
}

/// Decode a clip into its pairs, each preprocessed as it completes.
pub(crate) fn decode(input: &dyn VideoInput, video: &EncodedVideo) -> Result<Vec<Pair>, String> {
    let path = video.file.path();
    let probe = probe(path)?;
    let picks = sample(probe.frames, probe.fps, input.max_frames());
    let (w, h) = (probe.width, probe.height);
    let separator = input.markup().separator;
    let mut filter = select(&picks);
    if (w, h) != (probe.stored_width, probe.stored_height) {
        filter += &format!(
            ",format=rgb24,scale={w}:{h}:flags=bicubic+accurate_rnd+full_chroma_int:\
             param0=0:param1=0.5"
        );
    }
    let mut command = Command::new("ffmpeg");
    command
        .arg("-nostdin")
        .args(GUARDED)
        .arg("-i")
        .arg(path)
        .args(["-map", "0:v:0", "-vf", &filter])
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
    let mut last = None;
    let result = (|| {
        for (i, &want) in picks.iter().enumerate() {
            // A repeated pick reuses the frame already read.
            if last != Some(want) {
                stdout.read_exact(&mut frame).map_err(|e| match e.kind() {
                    std::io::ErrorKind::UnexpectedEof => format!(
                        "the video ended before frame {want} of the {} it declares",
                        probe.frames
                    ),
                    _ => format!("ffmpeg's frames could not be read: {e}"),
                })?;
                last = Some(want);
            }
            if i % 2 == 0 {
                held.clone_from(&frame);
            } else {
                let p = i / 2;
                let image = input
                    .preprocess_pair(&held, &frame, w, h)
                    .map_err(|e| format!("frame pair {p}: {e}"))?;
                pairs.push(Pair {
                    stamp: stamp(separator, p, picks[2 * p], probe.fps),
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
mod tests;
