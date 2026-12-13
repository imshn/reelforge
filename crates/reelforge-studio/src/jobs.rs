//! Long-running work (analysis, AI directing, export) on background threads.

use reelforge::ai::analyze::{analyze_asset, AnalyzeOpts};
use reelforge::ai::director::{self, Brief};
use reelforge::ai::ollama::Ollama;
use reelforge::plan::{self, EditPlan};
use reelforge::project::{Asset, Project};
use reelforge::render::{self, ExportOpts, ExportReport};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

pub enum Output {
    Analyzed(Vec<Asset>, Vec<String>),
    Directed { project: Project, plan: EditPlan, warnings: Vec<String> },
    Exported(ExportReport),
}

#[derive(Default)]
pub struct State {
    pub progress: f32,
    pub message: String,
    pub result: Option<Result<Output, String>>,
}

pub struct Job {
    pub name: String,
    pub state: Arc<Mutex<State>>,
    pub cancel: Arc<AtomicBool>,
}

impl Job {
    pub fn spawn(
        name: &str,
        ctx: eframe::egui::Context,
        f: impl FnOnce(&(dyn Fn(f32, &str) + Sync), &AtomicBool) -> Result<Output, String> + Send + 'static,
    ) -> Job {
        let state = Arc::new(Mutex::new(State::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let (st, c2, ctx2) = (state.clone(), cancel.clone(), ctx.clone());
        std::thread::spawn(move || {
            let prog = |p: f32, m: &str| {
                let mut s = st.lock().unwrap();
                s.progress = p;
                s.message = m.to_string();
                ctx2.request_repaint();
            };
            let r = f(&prog, &c2);
            st.lock().unwrap().result = Some(r);
            ctx2.request_repaint();
        });
        Job { name: name.into(), state, cancel }
    }
}

fn analyze_missing(assets: &mut [Asset], opts: &AnalyzeOpts, prog: &(dyn Fn(f32, &str) + Sync), base: f32, span: f32) -> Vec<String> {
    let todo: Vec<usize> = (0..assets.len()).filter(|&i| assets[i].analysis.is_none()).collect();
    let n = todo.len().max(1) as f32;
    let mut warns = vec![];
    for (k, &i) in todo.iter().enumerate() {
        let name = assets[i].name.clone();
        let p = |f: f32, m: &str| prog(base + span * (k as f32 + f) / n, &format!("{name}: {m}"));
        match analyze_asset(&mut assets[i], opts, &p) {
            Ok(w) => warns.extend(w),
            Err(e) => warns.push(format!("{name}: {e}")),
        }
    }
    warns
}

pub fn analyze(ctx: eframe::egui::Context, mut assets: Vec<Asset>, ollama: Ollama) -> Job {
    Job::spawn("Analysing footage", ctx, move |prog, _| {
        let opts = AnalyzeOpts { ollama, ..Default::default() };
        let w = analyze_missing(&mut assets, &opts, prog, 0.0, 1.0);
        Ok(Output::Analyzed(assets, w))
    })
}

/// Analyse anything new, let the director plan, and compile.
pub fn direct(
    ctx: eframe::egui::Context,
    mut project: Project,
    brief: Brief,
    ollama: Option<Ollama>,
    revise: Option<(EditPlan, String, Option<String>)>,
) -> Job {
    Job::spawn("AI edit", ctx, move |prog, _| {
        let opts = AnalyzeOpts { ollama: ollama.clone().unwrap_or_default(), describe_broll: ollama.is_some(), ..Default::default() };
        let warnings = analyze_missing(&mut project.assets, &opts, prog, 0.0, 0.7);
        prog(0.75, if ollama.is_some() { "the local LLM is planning the edit" } else { "planning the edit" });
        let plan = match revise {
            Some((old, instr, focus)) => director::revise(&project, &old, &instr, focus.as_deref(), ollama.as_ref()),
            None => director::direct(&project, &brief, ollama.as_ref()),
        };
        prog(0.95, "building the timeline");
        plan::compile(&plan, &mut project);
        prog(1.0, "done");
        Ok(Output::Directed { project, plan, warnings })
    })
}

pub fn export(ctx: eframe::egui::Context, project: Project, opts: ExportOpts) -> Job {
    Job::spawn("Export", ctx, move |prog, cancel| render::export(&project, &opts, prog, cancel).map(Output::Exported).map_err(|e| e.to_string()))
}
