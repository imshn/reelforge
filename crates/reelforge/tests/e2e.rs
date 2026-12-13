//! End-to-end: synthetic footage → analysis → edit plan → compile → export.
//! Skipped automatically when FFmpeg isn't installed.

use reelforge::ai::analyze::{analyze_asset, AnalyzeOpts};
use reelforge::plan::{compile, Action, Author, Decision, EditPlan};
use reelforge::project::*;
use reelforge::render::{export, ExportOpts};
use reelforge::time::Time;
use std::process::Command;
use std::sync::atomic::AtomicBool;

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

#[test]
fn ai_plan_to_finished_vertical_video() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not installed; skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!("reelforge-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("src.mp4");
    let st = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=48000:d=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&src)
        .status()
        .unwrap();
    assert!(st.success());

    let info = reelforge::media::probe(&src).unwrap();
    assert_eq!((info.width, info.height), (640, 360));
    assert!((info.duration.secs() - 4.0).abs() < 0.2);

    let mut p = Project::new("e2e", Preset::Vertical1080);
    let id = p.add_asset(src.clone(), info, AssetRole::Footage);
    let opts = AnalyzeOpts { transcribe: false, describe_broll: false, ..Default::default() };
    analyze_asset(p.asset_mut(id).unwrap(), &opts, &|_, _| {}).unwrap();
    assert!(p.asset(id).unwrap().subject_path.is_some());

    let mut plan = EditPlan::new("test", Preset::Vertical1080);
    plan.decisions = vec![
        Decision::new("cut-1", Author::Human, "", Action::Segment { asset: id, start: 2.0, end: 3.0, text: String::new(), tighten: false }),
        Decision::new("cut-2", Author::Human, "", Action::Segment { asset: id, start: 0.5, end: 1.5, text: String::new(), tighten: false }),
        Decision::new("zoom-1", Author::Human, "", Action::Zoom { segment: "cut-2".into(), at: 0.2, seconds: 0.5, scale: 1.2 }),
        Decision::new("hook", Author::Human, "", Action::Hook { text: "Hello".into(), seconds: 1.0 }),
        Decision::new("t", Author::Human, "", Action::Transition { segment: "cut-2".into(), kind: TransitionKind::Dissolve, seconds: 0.2 }),
        Decision::new("loud", Author::Human, "", Action::Loudness { lufs: -14.0 }),
    ];
    compile(&plan, &mut p);
    assert_eq!(p.duration(), Time::from_secs(2.0));
    // small output for speed
    p.settings.width = 270;
    p.settings.height = 480;
    let out = dir.join("out.mp4");
    let rep = export(&p, &ExportOpts::new(&out), &|_, _| {}, &AtomicBool::new(false)).unwrap();
    assert_eq!(rep.frames, 60);
    let l = rep.loudness.unwrap();
    assert!((l.output_lufs - -14.0).abs() < 1.0, "{l:?}");
    let oi = reelforge::media::probe(&out).unwrap();
    assert_eq!((oi.width, oi.height), (270, 480));
    assert!(oi.has_audio);
    assert!((oi.duration.secs() - 2.0).abs() < 0.15, "{}", oi.duration.secs());
    assert_eq!(oi.color_space, "bt709");
    let _ = std::fs::remove_dir_all(&dir);
}
