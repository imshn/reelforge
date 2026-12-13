//! The timeline widget: ruler, tracks, clips, captions and AI-decision lanes.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use reelforge::captions::Cue;
use reelforge::project::{ClipId, Project, TrackKind};
use reelforge::time::Time;

const GUTTER: f32 = 92.0;
const RULER: f32 = 26.0;
const TRACK_H: f32 = 54.0;
const LANE_H: f32 = 22.0;
const EDGE: f32 = 7.0;

pub enum Action {
    Seek(Time),
    Select(Option<ClipId>),
    Move {
        clip: ClipId,
        track: usize,
        start: Time,
    },
    TrimStart {
        clip: ClipId,
        t: Time,
    },
    TrimEnd {
        clip: ClipId,
        t: Time,
    },
    /// Drag began: snapshot for undo.
    BeginEdit,
}

#[derive(Clone, Copy)]
enum Drag {
    Scrub,
    Move { clip: ClipId, grab: f32, track: usize },
    TrimL { clip: ClipId },
    TrimR { clip: ClipId },
}

pub struct Timeline {
    /// Pixels per second.
    pub pps: f32,
    /// Seconds at the left edge.
    pub scroll: f32,
    drag: Option<Drag>,
    ghost: Option<(ClipId, usize, f32)>,
}

impl Default for Timeline {
    fn default() -> Self {
        Timeline { pps: 60.0, scroll: 0.0, drag: None, ghost: None }
    }
}

fn track_color(kind: TrackKind, ti: usize, ai: bool) -> Color32 {
    let base = match (kind, ti) {
        (TrackKind::Audio, _) => Color32::from_rgb(46, 130, 96),
        (_, 0) => Color32::from_rgb(64, 102, 196),
        _ => Color32::from_rgb(150, 88, 190),
    };
    if ai {
        base
    } else {
        base.gamma_multiply(0.85)
    }
}

impl Timeline {
    pub fn fit(&mut self, p: &Project, width: f32) {
        let d = p.duration().secs().max(1.0) as f32;
        self.pps = ((width - GUTTER - 20.0) / d).clamp(4.0, 400.0);
        self.scroll = 0.0;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, p: &Project, playhead: Time, selected: Option<ClipId>, cues: &[Cue]) -> Vec<Action> {
        let mut out = vec![];
        let n_tracks = p.tracks.len();
        let height = RULER + n_tracks as f32 * TRACK_H + 2.0 * LANE_H + 8.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height.max(ui.available_height())), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        let visuals = ui.visuals().clone();
        painter.rect_filled(rect, 0.0, visuals.extreme_bg_color);
        // zoom (ctrl/cmd + wheel or pinch) around the pointer, scroll with the wheel
        if resp.hovered() {
            let (zoom, scroll, ptr) = ui.input(|i| (i.zoom_delta(), i.smooth_scroll_delta(), i.pointer.hover_pos()));
            if (zoom - 1.0).abs() > 1e-3 {
                let anchor = ptr.map(|p| ((p.x - rect.left() - GUTTER) / self.pps + self.scroll).max(0.0)).unwrap_or(self.scroll);
                self.pps = (self.pps * zoom).clamp(2.0, 800.0);
                if let Some(pp) = ptr {
                    self.scroll = (anchor - (pp.x - rect.left() - GUTTER) / self.pps).max(0.0);
                }
            } else if scroll.x.abs() + scroll.y.abs() > 0.0 {
                self.scroll = (self.scroll - (scroll.x + scroll.y) / self.pps).max(0.0);
            }
        }
        let (pps, scroll) = (self.pps, self.scroll);
        let x_of = move |t: f64| rect.left() + GUTTER + ((t as f32 - scroll) * pps);
        let t_of = move |x: f32| (((x - rect.left() - GUTTER) / pps) + scroll).max(0.0) as f64;
        let track_y = move |i: usize| rect.top() + RULER + i as f32 * TRACK_H;
        let ghost = self.ghost;

        // ruler
        let ruler = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + RULER));
        painter.rect_filled(ruler, 0.0, visuals.faint_bg_color);
        let step = [0.1f32, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 300.0].into_iter().find(|s| s * self.pps >= 70.0).unwrap_or(600.0);
        let mut t = (scroll / step).floor() * step;
        while x_of(t as f64) < rect.right() {
            let x = x_of(t as f64);
            if x >= rect.left() + GUTTER {
                painter.line_segment([Pos2::new(x, ruler.bottom() - 8.0), Pos2::new(x, ruler.bottom())], Stroke::new(1.0, visuals.weak_text_color()));
                let label = if step < 1.0 { format!("{:.1}s", t) } else { Time::from_secs(t as f64).short().split('.').next().unwrap_or("").to_string() };
                painter.text(Pos2::new(x + 3.0, ruler.top() + 3.0), Align2::LEFT_TOP, label, FontId::monospace(10.0), visuals.weak_text_color());
            }
            t += step;
        }

        // tracks
        for (ti, tr) in p.tracks.iter().enumerate() {
            let y = track_y(ti);
            let row = Rect::from_min_size(Pos2::new(rect.left(), y), Vec2::new(rect.width(), TRACK_H));
            if ti % 2 == 1 {
                painter.rect_filled(row, 0.0, visuals.faint_bg_color.gamma_multiply(0.5));
            }
            let name = format!("{}{}", tr.name, if tr.muted && tr.kind == TrackKind::Audio { " (muted)" } else { "" });
            painter.text(Pos2::new(rect.left() + 8.0, y + TRACK_H / 2.0), Align2::LEFT_CENTER, name, FontId::proportional(12.0), visuals.text_color());
            let clip_painter = painter.with_clip_rect(Rect::from_min_max(Pos2::new(rect.left() + GUTTER, y), Pos2::new(rect.right(), y + TRACK_H)));
            for c in &tr.clips {
                let (mut x0, mut x1) = (x_of(c.start.secs()), x_of(c.end().secs()));
                let mut yy = y;
                if let Some((gid, gtrack, gstart)) = ghost {
                    if gid == c.id {
                        let d = x1 - x0;
                        x0 = x_of(gstart as f64);
                        x1 = x0 + d;
                        yy = track_y(gtrack);
                    }
                }
                if x1 < rect.left() + GUTTER || x0 > rect.right() {
                    continue;
                }
                let r = Rect::from_min_max(Pos2::new(x0 + 0.5, yy + 4.0), Pos2::new(x1 - 0.5, yy + TRACK_H - 4.0));
                let col = track_color(tr.kind, ti, c.decision.is_some());
                clip_painter.rect_filled(r, 4.0, col);
                if Some(c.id) == selected {
                    clip_painter.rect_stroke(r, 4.0, Stroke::new(2.0, Color32::from_rgb(255, 214, 0)), StrokeKind::Inside);
                }
                if r.width() > 30.0 {
                    let name = p.asset(c.asset).map(|a| a.name.clone()).unwrap_or_default();
                    let mut label = name;
                    if !c.zooms.is_empty() {
                        label.push_str(" +zoom");
                    }
                    if c.transition_in.is_some() {
                        label.insert_str(0, "> ");
                    }
                    clip_painter.with_clip_rect(r.shrink(3.0)).text(
                        r.left_top() + Vec2::new(5.0, 4.0),
                        Align2::LEFT_TOP,
                        label,
                        FontId::proportional(11.0),
                        Color32::WHITE,
                    );
                    if let Some(d) = &c.decision {
                        clip_painter.with_clip_rect(r.shrink(3.0)).text(
                            r.left_bottom() + Vec2::new(5.0, -4.0),
                            Align2::LEFT_BOTTOM,
                            format!("AI · {d}"),
                            FontId::proportional(9.5),
                            Color32::from_white_alpha(170),
                        );
                    }
                }
            }
        }
        // captions lane
        let ly = track_y(n_tracks) + 4.0;
        painter.text(Pos2::new(rect.left() + 8.0, ly + LANE_H / 2.0), Align2::LEFT_CENTER, "Captions", FontId::proportional(12.0), visuals.weak_text_color());
        let lane = painter.with_clip_rect(Rect::from_min_max(Pos2::new(rect.left() + GUTTER, ly), Pos2::new(rect.right(), ly + LANE_H)));
        for cue in cues {
            let (x0, x1) = (x_of(cue.start.secs()), x_of(cue.end.secs()));
            if x1 < rect.left() + GUTTER || x0 > rect.right() {
                continue;
            }
            let r = Rect::from_min_max(Pos2::new(x0, ly + 2.0), Pos2::new(x1 - 1.0, ly + LANE_H - 2.0));
            lane.rect_filled(r, 3.0, Color32::from_rgb(90, 84, 40));
            lane.with_clip_rect(r).text(r.left_center() + Vec2::new(3.0, 0.0), Align2::LEFT_CENTER, cue.text(), FontId::proportional(10.0), Color32::WHITE);
        }
        let ty = ly + LANE_H;
        painter.text(Pos2::new(rect.left() + 8.0, ty + LANE_H / 2.0), Align2::LEFT_CENTER, "Titles", FontId::proportional(12.0), visuals.weak_text_color());
        let lane = painter.with_clip_rect(Rect::from_min_max(Pos2::new(rect.left() + GUTTER, ty), Pos2::new(rect.right(), ty + LANE_H)));
        for o in &p.texts {
            let r = Rect::from_min_max(Pos2::new(x_of(o.start.secs()), ty + 2.0), Pos2::new(x_of(o.end.secs()), ty + LANE_H - 2.0));
            lane.rect_filled(r, 3.0, Color32::from_rgb(160, 70, 70));
            lane.with_clip_rect(r).text(r.left_center() + Vec2::new(3.0, 0.0), Align2::LEFT_CENTER, &o.text, FontId::proportional(10.0), Color32::WHITE);
        }

        // playhead
        let px = x_of(playhead.secs());
        if px >= rect.left() + GUTTER {
            painter.line_segment([Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())], Stroke::new(2.0, Color32::from_rgb(255, 80, 80)));
        }

        // interaction
        let hit = |pos: Pos2| -> Option<(usize, ClipId, f32, f32)> {
            if pos.x < rect.left() + GUTTER {
                return None;
            }
            for (ti, tr) in p.tracks.iter().enumerate() {
                let y = track_y(ti);
                if pos.y < y || pos.y > y + TRACK_H {
                    continue;
                }
                for c in &tr.clips {
                    let (x0, x1) = (x_of(c.start.secs()), x_of(c.end().secs()));
                    if pos.x >= x0 && pos.x <= x1 {
                        return Some((ti, c.id, x0, x1));
                    }
                }
            }
            None
        };
        if let Some(pos) = resp.hover_pos() {
            if let Some((_, _, x0, x1)) = hit(pos) {
                if (pos.x - x0).abs() < EDGE || (pos.x - x1).abs() < EDGE {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
            }
        }
        if resp.drag_started() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if pos.y < ruler.bottom() || hit(pos).is_none() {
                    self.drag = Some(Drag::Scrub);
                } else if let Some((ti, id, x0, x1)) = hit(pos) {
                    out.push(Action::BeginEdit);
                    out.push(Action::Select(Some(id)));
                    self.drag = Some(if (pos.x - x0).abs() < EDGE {
                        Drag::TrimL { clip: id }
                    } else if (pos.x - x1).abs() < EDGE {
                        Drag::TrimR { clip: id }
                    } else {
                        Drag::Move { clip: id, grab: t_of(pos.x) as f32 - t_of(x0) as f32, track: ti }
                    });
                }
            }
        }
        if let (Some(d), Some(pos)) = (self.drag, resp.interact_pointer_pos()) {
            let t = Time::from_secs(t_of(pos.x));
            match d {
                Drag::Scrub => out.push(Action::Seek(t)),
                Drag::TrimL { clip } => out.push(Action::TrimStart { clip, t }),
                Drag::TrimR { clip } => out.push(Action::TrimEnd { clip, t }),
                Drag::Move { clip, grab, track } => {
                    let row = (((pos.y - rect.top() - RULER) / TRACK_H).floor().max(0.0) as usize).min(n_tracks - 1);
                    let row = if p.tracks[row].kind == p.tracks[track].kind { row } else { track };
                    let mut start = (t.secs() as f32 - grab).max(0.0);
                    // snap to playhead and clip edges within 8 px
                    let mut snaps: Vec<f32> = vec![playhead.secs() as f32, 0.0];
                    for tr in &p.tracks {
                        for c in tr.clips.iter().filter(|c| c.id != clip) {
                            snaps.push(c.start.secs() as f32);
                            snaps.push(c.end().secs() as f32);
                        }
                    }
                    let dur = p.clip(clip).map(|c| c.duration().secs() as f32).unwrap_or(0.0);
                    for s in snaps {
                        if ((s - start) * pps).abs() < 8.0 {
                            start = s;
                        } else if ((s - (start + dur)) * pps).abs() < 8.0 {
                            start = s - dur;
                        }
                    }
                    self.ghost = Some((clip, row, start));
                }
            }
        }
        if resp.drag_stopped() {
            if let Some((clip, track, start)) = self.ghost.take() {
                out.push(Action::Move { clip, track, start: Time::from_secs(start as f64) });
            }
            self.drag = None;
        }
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                match hit(pos) {
                    Some((_, id, _, _)) => out.push(Action::Select(Some(id))),
                    None => {
                        out.push(Action::Select(None));
                        out.push(Action::Seek(Time::from_secs(t_of(pos.x))));
                    }
                }
            }
        }
        // keep the playhead in view while playing
        let view_end = self.scroll + (rect.width() - GUTTER) / self.pps;
        let ph = playhead.secs() as f32;
        if self.drag.is_none() && (ph > view_end || ph < self.scroll) {
            self.scroll = (ph - 1.0).max(0.0);
        }
        out
    }
}
