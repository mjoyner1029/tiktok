# Process references and manual control

## What the two screen recordings show

- [Street/car edit](https://www.tiktok.com/t/ZPNngs69e/) (opening, roughly
  0:00–0:01): DaVinci Resolve Studio with several stacked blue video clips
  over the main strip and intermittent green audio clips. In the playback
  just after that, the framing/person persist while the car changes from blue
  to red. This is consistent with a selective treatment or a tracked layer;
  the phone recording doesn't reveal how he built the mask or changed color.
- [Monaco edit](https://www.tiktok.com/t/ZPNngK7eh/) (roughly 0:00–0:02):
  Resolve shows repeated towers of short overlapping clips over a continuous
  green audio region. In the playback, especially around 0:03–0:05, there
  are shaped blue/pink light sweeps and several different moving pictures
  visible on the screen at once. These edits cannot be reproduced by
  replacing one full-frame cut with a white flash.

Use the clips as workflow evidence, not as un-cropped reference input. Most of
the outer frame is a static room and two screens with slightly different
playback times. Only a readable finished export or an isolated preview can
support precise timing/geometry measurements. No project file, effect
settings, LUT, plug-in or confirmed font is visible.

## What this changes about the work

A robust reconstruction needs animated picture-in-picture/panels or track
mattes for stacked imagery, a local or tracked grade when only one object
changes, shaped directional light elements, and precise cut/region audio
timing. These are separate from the story planner. The [panel workbench](render_panel_demo.py)
now composites three independently moving source clips over a base view,
with staggered motion into the right column. It was tested on Archive.13,
but it is an isolated demo, not an effect automatically inferred or applied
to a Reference Cut export.

For the next verification, compare the moving-panel workbench with the
cropped Monaco playback and determine whether there is enough evidence to
choose and time that effect automatically. If not, expose the preset as an
explicit choice rather than claiming it was inferred. Separately, test a tracked/qualified color change
against a background that should stay untouched.

## Manual control

[archive13-story-benchmark.json](archive13-story-benchmark.json) holds a
human-made, eight-second decision list on Miles's already-published source:
outside and arrivals → interior coverage → pink sneaker payoff → wide
interior resolution. One short cutaway returns to the crowd rather than
jumping to an unrelated setting. Its 15 distinct ranges consume 240 frames
with no duplicate source frames at 30 fps, all inside the same old export.
The source contains its original baked cuts and graphics. This is a useful
control for sequencing; it is neither the creator's timeline nor a test of
Miles's unavailable original rushes. Compare the hand cut and the automated
render on editorial choices, not just a pass count or number of effects.

Render the control locally using unaltered Archive.13 input:

```sh
python docs/calibration/render_hand_cut.py local-archive13.mp4 hand-cut.mp4
PYTHONPATH=. python docs/calibration/render_panel_demo.py local-archive13.mp4 panel-demo.mp4
```

### A/B result: visual continuity prototype

A prototype that scored similar surroundings and cutaway/return patterns
passed controlled tests. Initially it selected the same shots as the old
planner on Archive.13. Allowing equal-duration exchanges changed six of 21
shot positions but did not improve this control’s arrival-to-interior arc.
The previous edit changed among outside, arrival and interior phases 11
times; the candidate did so 12 times. The hand cut did so twice. These
counts were manually scored from the source shots for this fixture; they
are not a general style score. The candidate planner was **not** made the
default. This is a rejection criterion, not evidence of improved editing.
