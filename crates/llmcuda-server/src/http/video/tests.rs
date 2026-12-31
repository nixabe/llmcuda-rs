use super::super::media::{Media, tests::Scratch};
use super::super::vision::tests::looking;
use super::*;
use crate::http::error::Dialect;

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
fn packets_are_counted_and_a_clock_is_no_rate() {
    // Three at 24 a second, in Matroska's milliseconds, out of order as
    // their packets are.
    assert_eq!(counted("0.000000\n0.083000\n0.042000\n", 24.0), (3, 24.0));
    // The clock's thousand.
    let (frames, fps) = counted("1.000000\n1.500000\n2.000000\n", 1000.0);
    assert_eq!((frames, fps), (3, 2.0));
    // One frame, or no times: there is only what was declared.
    assert_eq!(counted("0.000000\n", 10.0), (1, 10.0));
    assert_eq!(counted("N/A\nN/A,\n\n", 10.0), (2, 10.0));
    assert_eq!(counted("", 10.0), (0, 10.0));
}

#[test]
fn each_sampled_frame_is_passed_on_once() {
    assert_eq!(select(&[0, 0]), "select='eq(n,0)'");
    assert_eq!(select(&[0, 7, 15]), "select='eq(n,0)+eq(n,7)+eq(n,15)'");
}

#[test]
fn a_probe_refuses_frames_no_model_is_shown() {
    let refused = parse_probe("width=16384\nheight=8192\nr_frame_rate=25/1\nnb_frames=9\n");
    assert!(refused.expect_err("too large").contains("pixel limit"));
}

#[test]
fn stamps_are_tenths_of_seconds() {
    let separator = "<|vid_frame_separator|>";
    assert_eq!(stamp(separator, 0, 0, 30.0), "Time: 0.0s");
    assert_eq!(
        stamp(separator, 1, 15, 30.0),
        "<|vid_frame_separator|>Time: 0.5s"
    );
    assert_eq!(
        stamp(separator, 3, 1001, 30_000.0 / 1001.0),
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
    assert_eq!(probe.frames, 0, "to be counted");
    assert!(!probe.fps_mode);
    let rotated = parse_probe(
        "width=1920\nheight=1080\nr_frame_rate=30000/1001\nnb_frames=90\nrotation=-90\n",
    )
    .expect("parses");
    assert_eq!((rotated.width, rotated.height), (1080, 1920));
    // ffmpeg 4's `-show_streams` names the rotation as a tag.
    let tagged =
        parse_probe("width=1920\nheight=1080\nr_frame_rate=30/1\nnb_frames=90\nTAG:rotate=90\n")
            .expect("parses");
    assert_eq!((tagged.width, tagged.height), (1080, 1920));
    assert!(parse_probe("width=0\nheight=0\n").is_err());
    assert!(has_fps_mode("n6.1") && has_fps_mode("5.1.2") && !has_fps_mode("5.0"));
}

#[test]
fn a_clip_over_the_inline_limit_is_told_where_to_go() {
    let clip = base64::engine::general_purpose::STANDARD.encode(vec![0u8; MOST_INLINE + 1]);
    let refused = decode_video_url(&format!("data:video/mp4;base64,{clip}"));
    let refused = refused.expect_err("a byte too many");
    assert!(refused.contains("/v1/files"), "{refused}");
}

/// Whether the two tools are here. Without them a test skips, and says so.
fn tools() -> bool {
    let there = |tool: &str| Command::new(tool).arg("-version").output().is_ok();
    let both = there("ffmpeg") && there("ffprobe");
    if !both {
        eprintln!("SKIP: no ffmpeg and ffprobe on PATH");
    }
    both
}

/// What `ffmpeg` with `args` writes to its standard output.
fn ffmpeg(args: &[&str]) -> Vec<u8> {
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error"])
        .args(args)
        .arg("pipe:1")
        .output()
        .expect("runs");
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{said}");
    output.stdout
}

/// A clip that was sent inline, as a request has it once it is brought in.
async fn staged(bytes: Vec<u8>) -> (std::sync::Arc<Media>, EncodedVideo) {
    let media = Media::new(crate::http::MediaConfig {
        urls: false,
        disk: 0,
    });
    let media = std::sync::Arc::new(media);
    let mut images = [EncodedImage::named(Named {
        kind: Kind::Video,
        source: Source::Clip(bytes.into()),
    })];
    let vision = looking(true);
    let brought = media.bring(Some(&vision), Dialect::OpenAi, &mut images);
    brought.await.expect("staged");
    let [image] = images;
    (media, image.video.expect("a clip"))
}

/// Every frame of `clip`, decoded with none dropped.
fn frames(clip: &Path, bytes: usize) -> Vec<Vec<u8>> {
    let path = clip.to_str().expect("text");
    let sync = ["-vsync", "passthrough"];
    let all = ffmpeg(&[
        "-i", path, sync[0], sync[1], "-f", "rawvideo", "-pix_fmt", "rgb24",
    ]);
    all.chunks_exact(bytes).map(<[u8]>::to_vec).collect()
}

#[tokio::test]
async fn the_frames_shown_are_the_sampled_ones() {
    if !tools() {
        return;
    }
    let vision = looking(true);
    let input = vision.images.video().expect("takes video");
    // Seconds, and frames a second: many times what is sampled, less than it
    // needs, and a single frame, which is both halves of its pair.
    let scratch = Scratch::new();
    for (seconds, rate, picked) in [("5", "24", 10), ("1", "3", 2), ("1", "1", 2)] {
        // Matroska, which does not say how many frames it has.
        let file = scratch.0.join(format!("{seconds}-{rate}.mkv"));
        let source = format!("testsrc2=size=128x96:rate={rate}:duration={seconds}");
        let made = Command::new("ffmpeg")
            .args(["-loglevel", "error", "-f", "lavfi", "-i", &source])
            .args(["-c:v", "ffv1"])
            .arg(&file)
            .status();
        assert!(made.expect("runs").success());
        let (_media, video) = staged(std::fs::read(&file).expect("a clip")).await;
        let every = frames(video.file().path(), 128 * 96 * 3);
        assert_eq!(
            every.len().to_string(),
            if seconds == "5" { "120" } else { rate }
        );
        let fps = probe(video.file().path()).expect("probes").fps;
        let picks = sample(every.len() as u32, fps, 600);
        assert_eq!(picks.len(), picked);
        let pairs = decode(input, &video).expect("decodes");
        assert_eq!(pairs.len(), picks.len() / 2);
        for (pair, picks) in pairs.iter().zip(picks.as_chunks::<2>().0) {
            let [first, second] = picks.map(|n| &every[n as usize]);
            let expected = input.preprocess_pair(first, second, 128, 96);
            assert_eq!(pair.image, expected.expect("cuts"), "{seconds}s at {rate}");
        }
        let plan = Plan::of(input, &video).expect("plans");
        assert_eq!(plan.pairs(), pairs.len());
    }
}

/// A list of files is not a clip, whatever its files are: one that is sent
/// here would have `ffmpeg` open files of this host.
#[tokio::test]
async fn a_list_of_other_files_is_no_clip() {
    if !tools() {
        return;
    }
    let source = "testsrc2=size=64x64:rate=5:duration=1";
    let clip = ffmpeg(&["-f", "lavfi", "-i", source, "-c:v", "mpeg4", "-f", "avi"]);
    let (_media, clip) = staged(clip).await;
    check(clip.file().path()).expect("a clip");
    let path = clip.file().path().display();
    for list in [
        format!("ffconcat version 1.0\nfile '{path}'\n"),
        format!("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n{path}\n#EXT-X-ENDLIST\n"),
        "v=0\no=- 0 0 IN IP4 127.0.0.1\nc=IN IP4 127.0.0.1\nm=video 9 RTP/AVP 96\n".to_owned(),
    ] {
        let (_media, listed) = staged(list.clone().into_bytes()).await;
        check(listed.file().path()).expect_err(&list);
    }
}
