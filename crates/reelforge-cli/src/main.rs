//! `reelforge` — AI-directed video editing from the command line.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use reelforge::ai::analyze::{analyze_asset, AnalyzeOpts};
use reelforge::ai::director::{self, Brief};
use reelforge::ai::ollama::Ollama;
use reelforge::ai::whisper;
use reelforge::media::{self, Codec};
use reelforge::plan::{self, EditPlan, Status};
use reelforge::project::{AssetRole, Preset, Project};
use reelforge::render::{self, ExportOpts};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

#[derive(Parser)]
#[command(name = "reelforge", version, about = "Local-AI video editor: your footage + a brief → a finished edit")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check FFmpeg, Whisper and Ollama.
    Doctor,
    /// One shot: import, analyse, let the AI direct, and render.
    Auto {
        /// Main footage files.
        footage: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        broll: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        music: Vec<PathBuf>,
        /// What you want, e.g. "45s Reel, punchy, hook in the first 2 seconds".
        #[arg(long, short)]
        brief: String,
        /// reels | reels60 | square | youtube | 4k (default: from the brief)
        #[arg(long)]
        preset: Option<String>,
        #[arg(long, short, default_value = "edit.mp4")]
        out: PathBuf,
        /// Don't call the LLM; use the built-in heuristic director.
        #[arg(long)]
        no_llm: bool,
        /// Ollama model (default: best installed).
        #[arg(long)]
        model: Option<String>,
        /// Skip Whisper.
        #[arg(long)]
        no_transcribe: bool,
        /// Use an existing whisper.cpp JSON (-ml 1 -sow -oj) for the first footage file.
        #[arg(long)]
        whisper_json: Option<PathBuf>,
        /// Also save the project and plan next to the output.
        #[arg(long)]
        save: bool,
        #[arg(long, default_value = "h264")]
        codec: String,
    },
    /// Create a project from files and analyse them.
    Analyze {
        footage: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        broll: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        music: Vec<PathBuf>,
        #[arg(long, short, default_value = "project.reelforge.json")]
        out: PathBuf,
        #[arg(long)]
        no_transcribe: bool,
        #[arg(long)]
        whisper_json: Option<PathBuf>,
    },
    /// Write an edit plan for a project.
    Direct {
        project: PathBuf,
        #[arg(long, short)]
        brief: String,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long, short, default_value = "plan.json")]
        out: PathBuf,
        #[arg(long)]
        no_llm: bool,
        #[arg(long)]
        model: Option<String>,
    },
    /// Revise a plan with a follow-up instruction ("tighten the middle").
    Revise {
        project: PathBuf,
        plan: PathBuf,
        instruction: String,
        /// Only about this decision id.
        #[arg(long)]
        decision: Option<String>,
        #[arg(long)]
        no_llm: bool,
        #[arg(long, short)]
        out: Option<PathBuf>,
    },
    /// Approve or reject decisions in a plan.
    Review {
        plan: PathBuf,
        #[arg(long, num_args = 1..)]
        approve: Vec<String>,
        #[arg(long, num_args = 1..)]
        reject: Vec<String>,
    },
    /// Compile a plan into the project and render it.
    Render {
        project: PathBuf,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long, short, default_value = "edit.mp4")]
        out: PathBuf,
        #[arg(long, default_value = "h264")]
        codec: String,
        /// Render only a range, e.g. 0:10
        #[arg(long)]
        range: Option<String>,
    },
    /// Measure loudness (EBU R128) and true peak of a file.
    Loudness { file: PathBuf },
}

fn progress_bar(label: &str) -> impl Fn(f32, &str) + Sync + '_ {
    move |f: f32, msg: &str| {
        eprint!("\r{label}: {:>3.0}% {msg:<40}", f * 100.0);
        if f >= 1.0 {
            eprintln!();
        }
    }
}

fn codec(s: &str) -> Result<Codec> {
    Ok(match s {
        "h264" => Codec::H264,
        "hevc" | "h265" => Codec::Hevc,
        "hw" | "videotoolbox" | "nvenc" => Codec::H264Hardware,
        "prores" => Codec::ProRes,
        _ => bail!("unknown codec {s} (h264, hevc, hw, prores)"),
    })
}

fn build_project(footage: &[PathBuf], broll: &[PathBuf], music: &[PathBuf], preset: Preset) -> Result<Project> {
    let mut p = Project::new(footage.first().and_then(|f| f.file_stem()).map(|s| s.to_string_lossy().to_string()).as_deref().unwrap_or("edit"), preset);
    for (files, role) in [(footage, AssetRole::Footage), (broll, AssetRole::Broll), (music, AssetRole::Music)] {
        for f in files {
            let info = media::probe(f)?;
            p.add_asset(std::fs::canonicalize(f).unwrap_or(f.clone()), info, role);
        }
    }
    if !p.assets.iter().any(|a| a.role == AssetRole::Footage) {
        bail!("give at least one footage file");
    }
    Ok(p)
}

fn analyze_all(p: &mut Project, transcribe: bool, whisper_json: Option<&Path>, o: &Ollama) -> Result<()> {
    let opts = AnalyzeOpts { transcribe: transcribe && whisper_json.is_none(), ollama: o.clone(), ..Default::default() };
    let n = p.assets.len();
    for i in 0..n {
        let name = p.assets[i].name.clone();
        let label = format!("[{}/{}] {}", i + 1, n, name);
        let pb = progress_bar(&label);
        let warns = analyze_asset(&mut p.assets[i], &opts, &pb)?;
        for w in warns {
            eprintln!("  note: {w}");
        }
    }
    if let Some(j) = whisper_json {
        let raw = std::fs::read(j)?;
        let t = whisper::parse_whisper_json(&raw)?;
        if let Some(a) = p.assets.iter_mut().find(|a| a.role == AssetRole::Footage) {
            eprintln!("  using transcript from {} ({} words)", j.display(), t.words.len());
            a.transcript = Some(t);
        }
    }
    Ok(())
}

fn ollama(model: Option<String>) -> Ollama {
    let mut o = Ollama::default();
    if let Some(m) = model {
        o.model = m;
    }
    o
}

fn print_plan(plan: &EditPlan, p: &Project) {
    eprintln!("\nEdit plan{}:", if plan.title.is_empty() { String::new() } else { format!(" “{}”", plan.title) });
    for d in &plan.decisions {
        let mark = match d.status {
            Status::Approved => "✓",
            Status::Rejected => "✗",
            Status::Proposed => "•",
        };
        eprintln!("  {mark} {:<10} {}", d.id, d.summary(Some(p)));
        if !d.reason.is_empty() {
            eprintln!("               why: {}", d.reason);
        }
    }
    for n in &plan.notes {
        eprintln!("  note: {n}");
    }
}

fn parse_range(s: &str) -> Result<(f64, f64)> {
    let (a, b) = s.split_once(':').context("range is start:end in seconds")?;
    Ok((a.parse()?, b.parse()?))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Doctor => {
            match media::check_ffmpeg() {
                Ok(v) => println!("✓ {v}"),
                Err(e) => println!("✗ {e}"),
            }
            match whisper::find_binary() {
                Some(b) => println!("✓ whisper.cpp: {}", b.display()),
                None => println!("✗ whisper.cpp not found (macOS: brew install whisper-cpp)"),
            }
            match whisper::find_model() {
                Some(m) => println!("✓ Whisper model: {}", m.display()),
                None => println!("✗ no Whisper model in {} (see README)", whisper::models_dir().display()),
            }
            let o = Ollama::default();
            match o.list_models() {
                Ok(ms) => {
                    println!("✓ Ollama at {} ({} models)", o.base, ms.len());
                    match o.text_model() {
                        Ok(m) => println!("  editing model: {m}"),
                        Err(e) => println!("  ✗ {e}"),
                    }
                    match o.vision() {
                        Ok(Some(m)) => println!("  vision model: {m}"),
                        _ => println!("  ✗ no vision model (optional: ollama pull qwen2.5vl:7b)"),
                    }
                }
                Err(e) => println!("✗ {e}"),
            }
        }
        Cmd::Auto { footage, broll, music, brief, preset, out, no_llm, model, no_transcribe, whisper_json, save, codec: c } => {
            let preset_hint = preset.as_deref().map(|s| Preset::parse(s).context("unknown preset")).transpose()?;
            let b = Brief::parse(&brief, preset_hint);
            let mut p = build_project(&footage, &broll, &music, b.preset)?;
            let o = ollama(model);
            analyze_all(&mut p, !no_transcribe, whisper_json.as_deref(), &o)?;
            eprintln!("directing…");
            let pl = director::direct(&p, &b, if no_llm { None } else { Some(&o) });
            print_plan(&pl, &p);
            plan::compile(&pl, &mut p);
            if save {
                let pf = out.with_extension("reelforge.json");
                p.save(&pf)?;
                std::fs::write(reelforge::project::plan_path_for(&pf), pl.to_json())?;
                eprintln!("saved {} and {}", pf.display(), reelforge::project::plan_path_for(&pf).display());
            }
            let pb = progress_bar("export");
            let rep = render::export(&p, &ExportOpts { codec: codec(&c)?, ..ExportOpts::new(&out) }, &pb, &AtomicBool::new(false))?;
            report(&out, &rep);
        }
        Cmd::Analyze { footage, broll, music, out, no_transcribe, whisper_json } => {
            let mut p = build_project(&footage, &broll, &music, Preset::Vertical1080)?;
            analyze_all(&mut p, !no_transcribe, whisper_json.as_deref(), &Ollama::default())?;
            p.save(&out)?;
            println!("{}", out.display());
        }
        Cmd::Direct { project, brief, preset, out, no_llm, model } => {
            let p = Project::load(&project)?;
            let preset_hint = preset.as_deref().map(|s| Preset::parse(s).context("unknown preset")).transpose()?;
            let o = ollama(model);
            let pl = director::direct(&p, &Brief::parse(&brief, preset_hint), if no_llm { None } else { Some(&o) });
            print_plan(&pl, &p);
            std::fs::write(&out, pl.to_json())?;
            println!("{}", out.display());
        }
        Cmd::Revise { project, plan: plan_path, instruction, decision, no_llm, out } => {
            let p = Project::load(&project)?;
            let pl = EditPlan::from_json(&std::fs::read_to_string(&plan_path)?)?;
            let o = Ollama::default();
            let new = director::revise(&p, &pl, &instruction, decision.as_deref(), if no_llm { None } else { Some(&o) });
            print_plan(&new, &p);
            let out = out.unwrap_or(plan_path);
            std::fs::write(&out, new.to_json())?;
            println!("{}", out.display());
        }
        Cmd::Review { plan: plan_path, approve, reject } => {
            let mut pl = EditPlan::from_json(&std::fs::read_to_string(&plan_path)?)?;
            for id in &approve {
                pl.set_status(id, Status::Approved);
            }
            for id in &reject {
                pl.set_status(id, Status::Rejected);
            }
            std::fs::write(&plan_path, pl.to_json())?;
            print_plan(&pl, &Project::default());
        }
        Cmd::Render { project, plan: plan_path, out, codec: c, range } => {
            let mut p = Project::load(&project)?;
            if let Some(pp) = plan_path {
                let pl = EditPlan::from_json(&std::fs::read_to_string(&pp)?)?;
                plan::compile(&pl, &mut p);
            }
            let pb = progress_bar("export");
            let rep = render::export(
                &p,
                &ExportOpts { codec: codec(&c)?, range: range.as_deref().map(parse_range).transpose()?, ..ExportOpts::new(&out) },
                &pb,
                &AtomicBool::new(false),
            )?;
            report(&out, &rep);
        }
        Cmd::Loudness { file } => {
            let a = media::decode_audio(&file, reelforge::Time::ZERO, None, 48_000, 2)?;
            let r = reelforge::dsp::loudness::measure(&a.data, 2, 48_000);
            println!("integrated {:.1} LUFS, true peak {:.1} dBTP, range {:.1} LU", r.integrated_lufs, r.true_peak_dbtp, r.lra);
        }
    }
    Ok(())
}

fn report(out: &Path, rep: &render::ExportReport) {
    println!("✓ {} — {:.1}s, {} frames in {:.1}s ({:.1} fps)", out.display(), rep.seconds, rep.frames, rep.elapsed, rep.frames as f64 / rep.elapsed.max(1e-6));
    if let Some(l) = &rep.loudness {
        println!("  loudness {:.1} → {:.1} LUFS, true peak {:.1} dBTP", l.input_lufs, l.output_lufs, l.output_true_peak);
    }
    if let Some(s) = &rep.srt {
        println!("  captions {}", s.display());
    }
}
