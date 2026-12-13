//! ReelForge Studio — the desktop editor.

// no console window behind the app in Windows release builds
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod jobs;
mod player;
mod timeline;

fn main() -> eframe::Result {
    let path = std::env::args().nth(1).map(std::path::PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("ReelForge Studio")
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([1000.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("ReelForge Studio", options, Box::new(move |cc| Ok(Box::new(app::Studio::new(cc, path)))))
}
