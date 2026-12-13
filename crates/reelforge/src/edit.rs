//! Timeline editing operations (split, trim, ripple delete, move, jump-cut)
//! and snapshot undo/redo.

use crate::project::{Clip, ClipId, Project};
use crate::time::{Range, Time};

/// Clips shorter than this are dropped instead of being left as slivers.
pub const MIN_CLIP: Time = Time(crate::time::FLICKS_PER_SEC / 30);

fn sort(p: &mut Project, ti: usize) {
    p.tracks[ti].clips.sort_by_key(|c| c.start);
}

/// Split the clip under timeline time `t`. Returns the id of the new right-hand clip.
pub fn split(p: &mut Project, id: ClipId, t: Time) -> Option<ClipId> {
    let (ti, ci) = p.find_clip(id)?;
    let t = p.settings.fps.snap(t);
    let c = p.tracks[ti].clips[ci].clone();
    if t <= c.start + MIN_CLIP || t >= c.end() - MIN_CLIP {
        return None;
    }
    let new_id = p.fresh_id();
    let src_t = c.to_source(t);
    let mut right = c.clone();
    right.id = new_id;
    right.start = t;
    right.src_in = src_t;
    right.transition_in = None;
    right.fade_in = Time::ZERO;
    let rel = t - c.start;
    right.zooms = c
        .zooms
        .iter()
        .filter(|z| z.at + z.duration > rel)
        .map(|z| {
            let mut z = *z;
            let s = z.at - rel;
            if s < Time::ZERO {
                z.duration += s;
                z.at = Time::ZERO;
            } else {
                z.at = s;
            }
            z
        })
        .collect();
    let left = &mut p.tracks[ti].clips[ci];
    left.src_out = src_t;
    left.fade_out = Time::ZERO;
    left.zooms.retain(|z| z.at < rel);
    for z in &mut left.zooms {
        if z.at + z.duration > rel {
            z.duration = rel - z.at;
        }
    }
    p.tracks[ti].clips.insert(ci + 1, right);
    Some(new_id)
}

/// Split every clip on every track at time `t`.
pub fn split_all(p: &mut Project, t: Time) -> usize {
    let ids: Vec<ClipId> = p.tracks.iter().flat_map(|tr| tr.clips.iter()).filter(|c| c.contains(t)).map(|c| c.id).collect();
    ids.into_iter().filter_map(|id| split(p, id, t)).count()
}

/// Shift everything that starts at or after `from` by `delta` on track `ti`;
/// when it is the main track (0), overlays and b-roll follow the story too.
fn shift_after(p: &mut Project, ti: usize, from: Time, delta: Time) {
    let tracks: Vec<usize> =
        if ti == 0 { (0..p.tracks.len()).filter(|&i| i == 0 || p.tracks[i].kind == crate::project::TrackKind::Video).collect() } else { vec![ti] };
    for i in tracks {
        for c in &mut p.tracks[i].clips {
            if c.start >= from {
                c.start += delta;
                if c.start < Time::ZERO {
                    c.start = Time::ZERO;
                }
            }
        }
    }
    if ti == 0 {
        for t in &mut p.texts {
            if t.start >= from {
                t.start += delta;
                t.end += delta;
            }
        }
    }
}

/// Delete a clip. With `ripple`, later material slides left to close the gap.
pub fn delete(p: &mut Project, id: ClipId, ripple: bool) -> bool {
    let Some((ti, ci)) = p.find_clip(id) else { return false };
    let c = p.tracks[ti].clips.remove(ci);
    if ripple {
        // Overlays that sat entirely on the removed region go with it.
        if ti == 0 {
            let r = Range::new(c.start, c.end());
            for tr in p.tracks.iter_mut().skip(1) {
                if tr.kind == crate::project::TrackKind::Video {
                    tr.clips.retain(|b| !(b.start >= r.start && b.end() <= r.end));
                }
            }
            p.texts.retain(|t| !(t.start >= r.start && t.end <= r.end));
        }
        shift_after(p, ti, c.end(), -(c.duration()));
    }
    true
}

/// Remove the timeline range `r` from every track (ripple), like a razor + ripple delete.
pub fn ripple_delete_range(p: &mut Project, r: Range) {
    if r.is_empty() {
        return;
    }
    for ti in 0..p.tracks.len() {
        let ids: Vec<ClipId> = p.tracks[ti].clips.iter().filter(|c| c.contains(r.start) || c.contains(r.end)).map(|c| c.id).collect();
        for id in ids {
            if let Some(c) = p.clip(id).cloned() {
                if c.contains(r.end) && r.end > c.start {
                    split(p, id, r.end);
                }
                if c.contains(r.start) && r.start > c.start {
                    split(p, id, r.start);
                }
            }
        }
        p.tracks[ti].clips.retain(|c| !(c.start >= r.start && c.end() <= r.end));
        for c in &mut p.tracks[ti].clips {
            if c.start >= r.end {
                c.start -= r.duration();
            }
        }
    }
    p.texts.retain(|t| !(t.start >= r.start && t.end <= r.end));
    for t in &mut p.texts {
        if t.start >= r.end {
            t.start -= r.duration();
            t.end -= r.duration();
        }
    }
}

fn asset_len(p: &Project, c: &Clip) -> Time {
    p.asset(c.asset).map(|a| if a.info.is_still { Time::MAX } else { a.info.duration }).unwrap_or(Time::MAX)
}

/// Move the clip's left edge to timeline time `t` (changes src_in; right edge stays).
pub fn trim_start(p: &mut Project, id: ClipId, t: Time) -> bool {
    let Some((ti, ci)) = p.find_clip(id) else { return false };
    let fps = p.settings.fps;
    let prev_end = if ci > 0 { p.tracks[ti].clips[ci - 1].end() } else { Time::ZERO };
    let c = &mut p.tracks[ti].clips[ci];
    let t = fps.snap(t);
    let min_t = (c.start - c.src_in).max(prev_end);
    let t = t.clamp(min_t, c.end() - MIN_CLIP);
    let d = t - c.start;
    c.start += d;
    c.src_in += d;
    for z in &mut c.zooms {
        z.at -= d;
    }
    c.zooms.retain(|z| z.at + z.duration > Time::ZERO);
    true
}

/// Move the clip's right edge to timeline time `t` (changes src_out).
pub fn trim_end(p: &mut Project, id: ClipId, t: Time) -> bool {
    let Some((ti, ci)) = p.find_clip(id) else { return false };
    let fps = p.settings.fps;
    let next_start = p.tracks[ti].clips.get(ci + 1).map(|n| n.start).unwrap_or(Time::MAX);
    let len = asset_len(p, &p.tracks[ti].clips[ci]);
    let c = &mut p.tracks[ti].clips[ci];
    let t = fps.snap(t);
    let max_t = c.to_timeline(len).min(next_start);
    let t = t.clamp(c.start + MIN_CLIP, max_t);
    c.src_out = c.to_source(t);
    true
}

/// Ripple trim: change the clip end and slide everything after it.
pub fn ripple_trim_end(p: &mut Project, id: ClipId, t: Time) -> bool {
    let Some((ti, ci)) = p.find_clip(id) else { return false };
    let old_end = p.tracks[ti].clips[ci].end();
    let len = asset_len(p, &p.tracks[ti].clips[ci]);
    let fps = p.settings.fps;
    let c = &mut p.tracks[ti].clips[ci];
    let t = fps.snap(t).clamp(c.start + MIN_CLIP, c.to_timeline(len));
    c.src_out = c.to_source(t);
    let delta = t - old_end;
    for (i, c) in p.tracks[ti].clips.iter_mut().enumerate() {
        if i > ci {
            c.start += delta;
        }
    }
    true
}

/// Place a clip on a track at `start`, overwriting whatever was there.
pub fn overwrite(p: &mut Project, ti: usize, mut clip: Clip) -> ClipId {
    clip.start = p.settings.fps.snap(clip.start);
    let r = Range::new(clip.start, clip.end());
    let ids: Vec<ClipId> = p.tracks[ti].clips.iter().filter(|c| c.start < r.end && c.end() > r.start).map(|c| c.id).collect();
    for id in ids {
        if p.clip(id).map(|c| c.contains(r.start) && c.start < r.start).unwrap_or(false) {
            split(p, id, r.start);
        }
        if p.clip(id).map(|c| c.contains(r.end) && c.start < r.end).unwrap_or(false) {
            split(p, id, r.end);
        }
    }
    p.tracks[ti].clips.retain(|c| !(c.start >= r.start && c.end() <= r.end));
    if clip.id == 0 {
        clip.id = p.fresh_id();
    }
    let id = clip.id;
    p.tracks[ti].clips.push(clip);
    sort(p, ti);
    id
}

/// Append to the end of a track.
pub fn append(p: &mut Project, ti: usize, mut clip: Clip) -> ClipId {
    clip.start = p.tracks[ti].clips.iter().map(|c| c.end()).max().unwrap_or(Time::ZERO);
    if clip.id == 0 {
        clip.id = p.fresh_id();
    }
    let id = clip.id;
    p.tracks[ti].clips.push(clip);
    id
}

/// Move a clip to (track, start) without overlapping. On the main track this is a
/// magnetic re-order: the clip is lifted out and dropped between neighbours.
pub fn move_clip(p: &mut Project, id: ClipId, to_track: usize, start: Time) -> bool {
    let Some((ti, ci)) = p.find_clip(id) else { return false };
    if to_track >= p.tracks.len() || p.tracks[to_track].kind != p.tracks[ti].kind {
        return false;
    }
    let start = p.settings.fps.snap(start.max(Time::ZERO));
    if to_track == 0 {
        let mut c = p.tracks[ti].clips.remove(ci);
        if ti == 0 {
            compact(p, 0);
        }
        let mid = start + Time(c.duration().0 / 2);
        let idx = p.tracks[0].clips.iter().position(|o| o.start + Time(o.duration().0 / 2) > mid).unwrap_or(p.tracks[0].clips.len());
        c.start = Time::ZERO;
        p.tracks[0].clips.insert(idx, c);
        compact(p, 0);
        return true;
    }
    let dur = p.tracks[ti].clips[ci].duration();
    let overlaps = p.tracks[to_track].clips.iter().any(|o| o.id != id && o.start < start + dur && o.end() > start);
    if overlaps {
        return false;
    }
    let mut c = p.tracks[ti].clips.remove(ci);
    c.start = start;
    p.tracks[to_track].clips.push(c);
    sort(p, to_track);
    if ti == 0 {
        compact(p, 0);
    }
    true
}

/// Close all gaps on a track (the main track is magnetic).
pub fn compact(p: &mut Project, ti: usize) {
    sort(p, ti);
    let mut t = Time::ZERO;
    for c in &mut p.tracks[ti].clips {
        c.start = t;
        t = c.end();
    }
}

/// Replace a clip with jump cuts that keep only `keep` (in *source* time).
/// Later material ripples left. Returns the new clip ids.
pub fn keep_source_ranges(p: &mut Project, id: ClipId, keep: &[Range]) -> Vec<ClipId> {
    let Some((ti, ci)) = p.find_clip(id) else { return vec![] };
    let orig = p.tracks[ti].clips[ci].clone();
    let fps = p.settings.fps;
    let mut pieces: Vec<Range> = keep
        .iter()
        .filter_map(|r| r.intersect(&Range::new(orig.src_in, orig.src_out)))
        .map(|r| Range::new(fps.snap(r.start), fps.snap(r.end)))
        .filter(|r| r.duration() >= MIN_CLIP)
        .collect();
    pieces = crate::time::merge_ranges(pieces, Time::ZERO);
    let new_len: Time = pieces.iter().fold(Time::ZERO, |a, r| a + r.duration());
    let delta = new_len - orig.duration();
    p.tracks[ti].clips.remove(ci);
    let mut t = orig.start;
    let mut ids = vec![];
    for (k, r) in pieces.iter().enumerate() {
        let mut c = orig.clone();
        c.id = if k == 0 { orig.id } else { p.fresh_id() };
        c.start = t;
        c.src_in = r.start;
        c.src_out = r.end;
        if k > 0 {
            c.transition_in = None;
        }
        c.zooms = orig
            .zooms
            .iter()
            .filter_map(|z| {
                let zs = orig.src_in + z.at;
                let zr = Range::new(zs, zs + z.duration).intersect(r)?;
                Some(crate::project::ZoomKey { at: zr.start - r.start, duration: zr.duration(), ..*z })
            })
            .collect();
        t += r.duration();
        ids.push(c.id);
        p.tracks[ti].clips.push(c);
    }
    for c in &mut p.tracks[ti].clips {
        if c.start >= orig.end() && !ids.contains(&c.id) {
            c.start += delta;
        }
    }
    sort(p, ti);
    if ti == 0 {
        for tr in p.tracks.iter_mut().skip(1) {
            if tr.kind == crate::project::TrackKind::Video {
                for c in &mut tr.clips {
                    if c.start >= orig.end() {
                        c.start += delta;
                    }
                }
            }
        }
    }
    ids
}

/// Snapshot-based undo/redo. Projects are small (no media), so cloning is cheap and bulletproof.
#[derive(Default)]
pub struct History {
    undo: Vec<(String, Project)>,
    redo: Vec<(String, Project)>,
}

impl History {
    pub const LIMIT: usize = 300;

    /// Call *before* mutating the project.
    pub fn record(&mut self, label: &str, p: &Project) {
        self.undo.push((label.to_string(), p.clone()));
        if self.undo.len() > Self::LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
    }
    pub fn undo(&mut self, p: &mut Project) -> Option<String> {
        let (label, prev) = self.undo.pop()?;
        self.redo.push((label.clone(), std::mem::replace(p, prev)));
        Some(label)
    }
    pub fn redo(&mut self, p: &mut Project) -> Option<String> {
        let (label, next) = self.redo.pop()?;
        self.undo.push((label.clone(), std::mem::replace(p, next)));
        Some(label)
    }
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::*;

    fn proj() -> Project {
        let mut p = Project::new("t", Preset::Landscape1080);
        let info = MediaInfo { duration: Time::from_secs(60.0), has_video: true, has_audio: true, width: 1920, height: 1080, ..Default::default() };
        let a = p.add_asset("a.mp4".into(), info, AssetRole::Footage);
        for (s, e) in [(0.0, 10.0), (20.0, 25.0)] {
            let c = Clip {
                id: 0,
                asset: a,
                start: Time::ZERO,
                src_in: Time::from_secs(s),
                src_out: Time::from_secs(e),
                gain_db: 0.0,
                fit: Fit::Fill,
                reframe: false,
                zooms: vec![],
                transition_in: None,
                fade_in: Time::ZERO,
                fade_out: Time::ZERO,
                mute: false,
                decision: None,
            };
            append(&mut p, 0, c);
        }
        p
    }

    #[test]
    fn split_and_ripple_delete() {
        let mut p = proj();
        let first = p.tracks[0].clips[0].id;
        let right = split(&mut p, first, Time::from_secs(4.0)).unwrap();
        assert_eq!(p.tracks[0].clips.len(), 3);
        assert_eq!(p.clip(right).unwrap().src_in, Time::from_secs(4.0));
        assert!(delete(&mut p, right, true));
        assert_eq!(p.tracks[0].clips[1].start, Time::from_secs(4.0));
        assert_eq!(p.duration(), Time::from_secs(9.0));
    }

    #[test]
    fn keep_ranges_makes_jump_cuts() {
        let mut p = proj();
        let first = p.tracks[0].clips[0].id;
        let ids = keep_source_ranges(&mut p, first, &[Range::secs(1.0, 3.0), Range::secs(5.0, 6.0)]);
        assert_eq!(ids.len(), 2);
        assert_eq!(p.tracks[0].clips[1].start, Time::from_secs(2.0));
        assert_eq!(p.tracks[0].clips[2].start, Time::from_secs(3.0));
        assert_eq!(p.duration(), Time::from_secs(8.0));
    }

    #[test]
    fn trims_respect_source_bounds() {
        let mut p = proj();
        let first = p.tracks[0].clips[0].id;
        trim_start(&mut p, first, Time::from_secs(-5.0));
        assert_eq!(p.clip(first).unwrap().src_in, Time::ZERO);
        trim_end(&mut p, first, Time::from_secs(30.0));
        // cannot overlap the next clip on the track
        assert_eq!(p.clip(first).unwrap().end(), Time::from_secs(10.0));
    }

    #[test]
    fn magnetic_reorder_and_undo() {
        let mut p = proj();
        let mut h = History::default();
        let second = p.tracks[0].clips[1].id;
        h.record("move", &p);
        assert!(move_clip(&mut p, second, 0, Time::ZERO));
        assert_eq!(p.tracks[0].clips[0].id, second);
        assert_eq!(p.tracks[0].clips[1].start, Time::from_secs(5.0));
        h.undo(&mut p);
        assert_eq!(p.tracks[0].clips[1].id, second);
        h.redo(&mut p);
        assert_eq!(p.tracks[0].clips[0].id, second);
    }

    #[test]
    fn ripple_range() {
        let mut p = proj();
        ripple_delete_range(&mut p, Range::secs(8.0, 12.0));
        assert_eq!(p.duration(), Time::from_secs(11.0));
    }
}
