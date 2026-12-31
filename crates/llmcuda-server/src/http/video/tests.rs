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
    assert_eq!(probe.frames, 100);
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
