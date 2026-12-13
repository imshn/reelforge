# The edit plan (`reelforge.editplan/1`)

The edit plan is how the AI tells the engine what to do, and how you review it.
It is plain JSON. The engine compiles it into a timeline deterministically, so
the same plan always gives the same edit, and changing one decision's status
rebuilds the timeline instantly.

```json
{
  "schema": "reelforge.editplan/1",
  "brief": "45s Reel about money, punchy, hook in first 2s",
  "preset": "vertical1080",
  "target_seconds": 45.0,
  "title": "The money mistake",
  "decisions": [
    {"id": "cut-1", "type": "segment", "status": "proposed", "by": "llm",
     "reason": "Bold claim, best hook", "asset": 1, "start": 12.12, "end": 15.75,
     "text": "You should never invest money you need…", "tighten": true},
    {"id": "hook", "type": "hook", "text": "Stop doing this", "seconds": 2.5, "reason": "…"},
    {"id": "zoom-1", "type": "zoom", "segment": "cut-1", "at": 0.6, "seconds": 1.4, "scale": 1.18, "reason": "…"},
    {"id": "broll-1", "type": "broll", "asset": 2, "src_start": 1.0, "segment": "cut-4", "at": 0.3, "seconds": 2.8, "reason": "…"},
    {"id": "trans-1", "type": "transition", "segment": "cut-2", "kind": "punch", "seconds": 0.22, "reason": "…"},
    {"id": "music", "type": "music", "asset": 3, "src_start": 0.0, "gain_db": -18.0, "duck_db": 8.0, "reason": "…"},
    {"id": "captions", "type": "captions", "preset": "bold_pop", "uppercase": true, "emphasis": ["never"], "reason": "…"},
    {"id": "reframe", "type": "reframe", "mode": "auto", "reason": "…"},
    {"id": "grade", "type": "grade", "look": "punchy", "exposure": 0.0, "reason": "…"},
    {"id": "loudness", "type": "loudness", "lufs": -14.0, "reason": "…"}
  ],
  "notes": ["Planned by local LLM qwen2.5:7b."]
}
```

Rules the compiler follows:

- **Segments** are the story, in the order they appear in the list. Times are
  source seconds. `tighten` removes pauses and filler words inside the segment
  (never cutting through a real word) and bridges tiny gaps so it doesn't stutter.
- **Zoom / b-roll / transition** refer to a segment by id; `at` is source
  seconds from that segment's start, mapped through any tightening.
- **Status** is `proposed` (included), `approved` (included, survives revisions)
  or `rejected` (excluded). Rejecting a segment also drops everything that
  depends on it.
- Clips the compiler creates carry their decision id; clips you add by hand
  don't, so re-applying a plan never touches your own clips.

What the LLM sees and returns is a simpler, schema-constrained format: it picks
numbered *moments* (sentences with timing, energy and pace), which the engine
maps back to exact word-aligned times, validates (unknown ids, wrong asset
roles, duration target) and turns into this plan.
