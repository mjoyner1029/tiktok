# Reference Cut: the personal editor

Feed it one or more public TikTok links or local reference videos, then drop in your
original clips. References are style templates, not a source of output footage.

## Run it on your Mac

From the repository root, with Python 3.10+ and Homebrew available:

```sh
brew install ffmpeg yt-dlp
python3 -m venv .personal-venv
source .personal-venv/bin/activate
python -m pip install -r requirements-personal.txt
python -m tiktok_engine.personal
```

Open **http://127.0.0.1:8765** on that Mac. FFmpeg is required; yt-dlp is needed
only for TikTok links. This is a separate entry point: no npm install, Docker,
database, credentials, or AI API key. Press Ctrl+C in the terminal to stop it.
Use `--output-dir /path/to/folder` to save elsewhere or `--port 8766` if that
port is busy.

## Make a video

1. Paste public TikTok video or share links, one per line, or drop in local
   reference videos. You can mix up to four links and files, with three minutes
   of reference footage total. If a link can't be fetched, remove it and use a
   local copy you have permission to use. No TikTok credentials are needed and
   nothing is posted.
2. Add 1–160 original footage clips. By default the first clip sets export
   orientation and proportions: vertical footage stays vertical even with a
   landscape reference. If mixing orientations, put your preferred shape first
   or pick a specific export shape. **Fill** lets the editor reframe to fill
   the output; **Fit** keeps the full input frame. The upload is capped at 4 GiB.
3. Enter optional custom overlay text. The recording overlay is on by default
   and always shows **REC**, a red dot, and two pairs of plus marks, even when
   the title is blank. Type your title without decoration. Recognizable
   lettering from the first matching reference guides the overlay, or the
   editor uses its bundled recording font. Upload the original TTF or OTF if
   you know the exact font. An exact visual font match isn't guaranteed.
4. Click **Create edit**. Preview and download one MP4 or find it in
   `~/Personal Video Edits`. The editor alternates short runs of editing cues
   from the references, preserving their recognizable shot framing, transitions,
   and grading where possible. It uses clean cuts when switching references.
   Stable black bars on a reference are ignored for analysis; this does not add
   bars to your footage or change its export orientation.
   The style report lists the reference that guided each output shot.

Click **Replace references (keep my clips)** to reset the links, reference files,
and old font override without losing your footage or custom overlay text. Each
render analyzes the newly supplied references.

## Choose the length independently

The browser starts in **Whole trip — every usable clip**. This mode includes
one continuous excerpt from every readable source. It uses embedded capture
times when all inputs have them. Otherwise, it uses upload order. It groups
long gaps in capture time into chapters. Capture time is not proof that the
editor understands the scene.

Whole trip selects the runtime from the recorded clips and the reference's
rhythm, not the reference's total runtime. It preserves a full-frame fit and
the shape of the first usable source. The export is limited to 180 seconds.
If you want longer excerpts, divide a large trip into chronological batches
and render each batch in Whole trip mode. The report maps every included
clip to exact source and output frame ranges and lists any unreadable or
technically too-short inputs. The editor rejects a plan with omitted or
duplicated usable clips. Very brief recorded inserts with at least three
usable frames can appear as clean cuts rather than being discarded.

Whole trip uses local visual measurements to choose excerpts and restrained
grading. It does not let the optional AI planner replace a source, does not
retime the excerpts, and measures rather than reapplies correction in the
encoded review. Subject understanding and exact creative likeness still
require review.

Choose **Automatic from my footage** for a shorter highlight edit of about
two-thirds of your usable footage, up to one minute. Choose **Set a custom
length** for any length from 0.25 to 180 seconds, or **Match total reference
length** if timing the output to the original matters. The editor does not
repeat footage to reach a target. If your clips cannot cover a custom length,
it asks for more footage or a shorter target.

Shorter edits keep the reference sequence in order but prioritize the beats
that shape its rhythm: long holds, changes in shot scale, detected flash pulses,
and both sides of a recognized transition. A dissolve, wipe, dip or whip depends
on the reference's neighboring shots; when that pair cannot be preserved, the
editor uses a clean cut instead of inserting an unrelated effect. Longer edits
reuse the rhythm on fresh source segments, not by looping the reference footage.
The style report maps output shots to their reference times and shows which
flashes and transitions were rendered.
If you select **Use uploaded reference file audio**, the soundtrack stays at its original
speed. Shorter edits trim it, and longer edits have silence after it ends.
Only the first reference supplies audio; other references contribute visual
style only. When the first reference's cuts show a clear timing relationship
to soundtrack attacks, the editor can move nearby cuts by up to two frames
without changing runtime. It preserves the visual plan when evidence is weak
or the shift would make the footage not fit.

## Optional: local AI shot selection

The standard editor uses no model. To use a local vision model for choosing
moments, install [Ollama](https://ollama.com/download) and start it in
[local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollama-cloud).
When running it from Terminal, quit an already running Ollama app first, then:

```sh
OLLAMA_NO_CLOUD=1 ollama serve
```

In another Terminal, download the [Gemma 3 4B vision model](https://ollama.com/library/gemma3:4b)
once. This fetches model weights; it does not upload your footage.

```sh
ollama pull gemma3:4b
```

Launch Reference Cut as usual, then check **Use local AI to choose moments**.
An optional story note can call out the action or sequence you care about.
Use `--vision-model gemma3:12b` or `--vision-model gemma3:27b` when launching
if you already installed that local model and have the memory to run it.

The model sees numbered still contact sheets of reference moments and usable
windows in your clips. It proposes an ordered sequence (e.g., wide shot →
action → detail → reaction) from those windows. It cannot set file paths,
run commands, invent footage, or change the reference rhythm. The editor
validates candidate IDs and rejects any short or overlapping source ranges,
then renders through the same color, motion, transition and audio pipeline.
Expand **What matched and what didn’t** to see which selections came from
the model and where it fell back to rules. The model sees visuals only;
it does not transcribe dialogue, listen to audio, or replace a professional editor.

AI is opt-in per edit. It only calls the trusted Ollama service on
`127.0.0.1:11434` and uses whitelisted, locally installed vision models
(no hosted model IDs or external callbacks). Don't substitute a proxy
or run Ollama on an exposed interface. If the service or model is missing,
times out, or returns unusable choices, the rules-based editor makes the
remaining selections. For long references, the model considers up to 54
shots within its planning budget. Rendering is separate and may take longer.

## What gets matched

Reference Cut makes a shot-level edit plan. It doesn't just apply a cut counter:

- **Transitions:** Finds hard cuts and tries to distinguish dissolves, flash
  cuts, short dips to black, whip-style blur, and directional wipes. It looks for specific pixel
  cues and actually renders supported effects with your footage. A separate detector can restore short in-shot exposure flashes without
  inserting more cuts. Detected flashes use a measured tint and coarse light
  falloff rather than painting every pixel white; only the low-resolution
  intensity pattern is retained, not reference scene pixels. Wipes and cross-dissolve blending use adapted FilmCraft render math. If a boundary
  is unclassified, the report marks that it fell back to a cut.
- **Color:** Uses [adapted FilmCraft code](../third_party/filmcraft/README.md)
  for the Oklab conversion and skin-tone guard. The editor compares a
  monotonic tone curve, split-tone bias, and saturation against non-flash
  reference frames, using the actual visible source crop as the sample.
  Both the original linear curve and an adapted HyperFrames shape-preserving
  cubic curve are evaluated; the lower-error candidate wins under the skin-hue
  guard. Stable reference frames are preferred over transition/flash frames.
  The report includes the fitted curve type and sampled before/after error,
  which are diagnostic values, not evidence of exact matching.
  It grades the shot only if the measured color match improves. It approximates an SDR look, not an original
  grading preset or an exact LUT. Tagged HDR10/PQ and HLG inputs are converted
  to Rec.709 SDR before analysis and export. HDR needs an FFmpeg build with
  `zscale` and `tonemap`. Proprietary Dolby Vision Profile 5 requires an SDR copy.
- **Framing and movement:** Looks for similar shot scale and movement across the
  sequence, using different moments within each source clip. **Fill** adjusts crop placement with a visual saliency cue and
  applies inferred pan/zoom when the reference shows coherent frame movement.
  The planner prefers intact moments over sampled windows with an apparent
  pre-existing hard cut. For short inputs it also tries to pack the whole
  edit into uninterrupted source scenes. The report flags known or probable
  source cuts that still fall inside a planned shot.
  **Fit** preserves the entire frame and disables added pan/zoom. Rules-only mode doesn't infer subjects or story. Optional local AI uses
  visual cues to order the available footage.
- **Graphics:** Rebuilds a recording overlay with a red dot beside REC, two
  pairs of plus marks, and an optional title. It uses the first detected paired
  layout for placement and compares persistent REC letter shapes against
  licensed fonts, or uses a default layout if none is detected. It does not copy overlay pixels or captions from the references.
- **Timing and audio:** Uses the reference cut rhythm at 30 fps and renders
  effects inside the timeline without reducing its length. You can opt into
  the soundtrack of a reference file you supplied; URL references are video-only.
  The editor doesn't infer a new sound design track.
- **Review:** Expand **What matched and what didn’t** under the preview. It lists
  the actual source clip and offset, grade and motion choices, and how each
  transition was handled.

A finished video doesn't reveal its original project, raw footage, plugins,
fonts, or exact speed curves. The current matcher does not reconstruct
captions, custom overlays beyond the supported HUD, arbitrary effects, or exact speed ramps, and some
transitions are ambiguous. It does not promise an exact match. Inspect the
preview and the report before using the result.

The server binds only to `127.0.0.1`. The browser uploads files to the local
process, not a cloud service. Public reference links are downloaded from TikTok. Optional AI sends stills
only to the local loopback Ollama service. Your footage and MP4s are not
sent to a hosted AI provider.
Inputs and intermediate files are temporary; successful MP4s stay on disk.
This is not a public deployment profile. Don't reverse-proxy it or expose it
to other computers.

## Run the offline checks

```sh
python -m unittest discover -s tests_personal -v
```

The integration tests send generated reference and source clips through the
local HTTP entry point and check timing, aspect ratio, audio routing and video
seeking. Style fixtures check transition classification and encoded output pixels. The URL path uses a mocked download in automated tests; TikTok access
depends on the link and its availability when you run it.

## Bundled overlay font

[Archivo Black](https://github.com/google/fonts/tree/4662aa00aa3cbe69de11428b65ead922c2ab9683/ofl/archivoblack)
is distributed under the [SIL Open Font License](../tiktok_engine/personal_assets/ArchivoBlack-OFL.txt).
The built-in match is a visual approximation. The editor does not identify
an exact original font from flattened video or redraw arbitrary captions.


### How shot selection follows the reference

Reference Cut now looks for a sequence of similar compositions rather than just
matching the number of cuts. A reference may move from a wide frame to a compact
detail, hold on a calmer shot, then cut into stronger motion. The editor samples
different moments within each source clip and scores a candidate using estimated
shot scale, movement, composition, and light. It also compares the change in
shot scale and activity across each cut with the reference. It fills the planned
timeline without using the same source frames twice. With crop-to-fill, framing
uses salient content or a reliably detected face to guide crop placement.

The export report shows reference and selected framing estimates, plus the number
of assignments changed from the initial timing plan. These are visual estimates,
not labels for actions, emotions, or objects. Optional local AI may interpret
subjects and actions from sampled stills, but neither method can supply a missing
angle or reliably reverse-engineer the reference director's intent. Give the
editor wide, medium, and close coverage if the look depends on all three.

For a practical city-recap and fit-check shooting plan, see the [ghostrideneeko field guide](GHOSTRIDE_FIELD_GUIDE.md).

## Reference regression set

These [six user-selected posts](https://www.tiktok.com/@ghostrideghostride)
are a manual acceptance set. Test each on the same source footage and runtime:
changing the reference should change the pace and color, not the output shape
or target duration. Cut counts below are detector estimates, not ground truth.

- [Coastal recap](https://www.tiktok.com/t/ZPNnQ1Bkw/): longer landscape holds
  and flash cuts. Check the optional first-reference soundtrack against accents.
- [Street and car recap](https://www.tiktok.com/t/ZPNnQ63vg/): quick inserts and
  a flash cut; don't substitute dissolves where the evidence shows hard cuts.
- [Camera, architecture and city](https://www.tiktok.com/t/ZPNnQuGJF/): mixed
  holds and quick inserts with relatively few detected flashes.
- [NYC](https://www.tiktok.com/t/ZPNnQhF7V/): fast cuts with brief exposure
  pulses. Shortening should keep recognizable pulses without adding extra cuts.
- [Street and café recap](https://www.tiktok.com/t/ZPNnQQoQB/): a dense, nearly
  20-second sequence with distinct warm and cool scenes.
- [Letterboxed Tokyo](https://www.tiktok.com/t/ZPNnQCYqp/): landscape picture
  embedded in portrait. Ignoring black bars increased detected cuts from 1
  to 23 in the test; a portrait source should still export portrait.

Saved renders and previously edited clips can verify the mechanics, but have
baked-in cuts and graphics. Use original camera clips for a side-by-side check
of shot choice, sequence, and style fidelity.

The alternative **Dela Gothic One** Latin subset is from the
[Google Fonts source](https://github.com/google/fonts/tree/main/ofl/delagothicone)
and is distributed with [its SIL Open Font License](../tiktok_engine/personal_assets/DelaGothicOne-OFL.txt).
The subset reduces upload size and doesn't identify the original editor's font.
Use a supplied font file for an exact known face.

### Real motion in the edit

When a reference shows a reliable pan or zoom path, the Fill mode applies
intermediate crop and zoom keyframes to the footage instead of just moving
between two endpoints. It compares that path with any motion already in the
selected footage. Fit mode intentionally preserves the whole source frame.

Where the reference gives convincing evidence of a directional whip or
cross-zoom, the FilmCraft-based compositor shifts, scales and blurs the
outgoing and incoming **moving** clips. Dissolves and geometric wipes now
also sample motion on both sides instead of holding one clip's seam frame.
Nothing is added to the running time. The shot report lists the camera
keyframes and tells you which transitions used both moving clips.

For longer, well-tracked shots with compatible movement, Reference Cut also
maps the source positions to the reference’s speed progression. It leaves
the selected shot duration unchanged and skips shots with retained original
audio so speech and music stay in sync. It reports every applied time map.

This is a targeted FilmCraft port, not its complete editor. It does not
infer a motion effect for every hard cut or recover the original project.

The [process-reference and hand-cut calibration](calibration/PROCESS_NOTES.md)
documents the layered Resolve examples, a reproducible 8-second control
edit, and an opt-in moving-panel test. The default automated planner has
not been switched to the unproven continuity prototype.

## Editorial opening typography (optional)

Select **Editorial opening title** to turn your own title into a large amber
display line and add an optional smaller serif line. It appears for the first
three seconds (or the full edit if shorter). REC, the red dot and both pairs of
plus marks remain independent and visible throughout. Both empty fields mean
no editorial title. The default recording-label mode remains unchanged.
The two fonts are sized against the actual export geometry, not stretched from
the reference. A supplied font overrides the display face; the bundled serif
remains separate. The report identifies this as a selected preset rather than
claiming the reference font was automatically recognized.

Design research, December 28, 2026:

- [Anderson Tai, Day 5](https://www.instagram.com/reel/DhQtLZOxuYK/):
  observable frames show a large heavy amber display face, a bold white
  emphasis treatment and much smaller warm serif captions. The posted
  caption says filming, but the visible opening identifies fonts.
  This preset implements the typographic hierarchy only; exact font identity,
  spoken tutorial details and foreground-subject masking were not verified.
- [Cormac Hayden](https://www.instagram.com/reel/Dg_y32-xYfn/):
  observable frames show a speaker in the bottom/lower center and explanatory
  image cards above, with concise small labels. This is a separate
  picture-in-picture/layout research reference, not evidence of an editing
  algorithm; semantic image-card selection is not implemented here.

These are research links. The editor does not retrieve these reels or their
audio, reuse their words or graphics, or turn them into default source media.
The user supplies their own footage and title. Both font files are distributed
under their accompanying licenses.

## Camera log normalization (optional)

Kai's [log-to-film example](https://www.instagram.com/reel/DhRgO3SOpkP/) is a
reference for the distinction between camera normalization and creative color
grading. The public reel explicitly demonstrates Insta360 log footage, but we
do not have the original camera file or the creator's grading node setup.

The editor now accepts a user-supplied camera manufacturer's **log-to-Rec.709
SDR 3D .cube LUT**. In the browser, select the LUT and its input YUV matrix
and range; use it only if every original clip was shot in the exact same log
profile. For Insta360 Luna-series I-Log the manufacturer's documentation
specifies Rec.2020 source color space. Confirm the signal range from your
camera/export metadata and obtain the correct SDR LUT from the
[Insta360 guide](https://onlinemanual.insta360.com/lunaultra/en-us/operation-tutorials/shooting-preview/shooting-specs/i-log).
Do not choose the ST2084 HDR LUT or a LUT meant for a different profile.
For mixed cameras/log/SDR, convert individual clips externally first, then
use the editor without this option. The editor rejects tagged HDR inputs in
a camera-LUT job rather than applying both transforms.

Normalization runs before shot color measurement and creative reference
matching, and before any output padding. It is applied only to the original
footage, not the finished reference. Without a LUT, existing behavior is
unchanged. The color report records the requested matrix, signal range,
cube size and count of converted clips; these describe the applied
transformation, not a guarantee of visual or technical accuracy for unknown
camera settings. The parser accepts pure 3D CUBE tables of size 2–65, up to
16 MiB, with numeric finite rows and optional domain bounds. It validates
and rewrites the file before invoking FFmpeg's tetrahedral LUT filter.

No reference soundtrack or pixels are retrieved or reused for this feature.
The example's exact creative grade remains unverified, and a finished
social video cannot reveal its original LUT or grading nodes.

### Automatic render review (experimental)

The browser's **Review encoded edit and refine color when measurements
improve** switch enables an additional local analysis pass after initial
shot rendering. Direct Python callers can opt in with `auto_review=True`.
The editor compares the actual encoded shot's shadows, highlights and
palette to stable reference samples, attempts one residual LUT per selected
shot, renders a complete replacement from the same source, and retains the
replacement only if reserved temporal samples improve by at least 5% and
0.005 color-distance units, with clipping and skin-hue guards and unchanged
frame count. A failed/noisy candidate leaves the original shot untouched.
No correction is attempted on fewer than 12 stable frames or on letterboxed
shots with mismatched aspect ratios. A maximum of 12 candidate renders is
allowed per job; this can be slower, so the switch can be disabled.

Use **Download edit report (JSON)** beside the MP4 to retain exact normalized 30-fps output and source-timeline frame positions (not native-frame indices), the style plan and measurements for later review. It is a diagnostic report, not a portable project capable of exact re-rendering. Each export is separately named.

The resulting report distinguishes measured color distance, attempted and
accepted refinements, and independently detected hard-cut evidence in the
assembled MP4. It confirms output shape and frame count. Transition and
flash windows are omitted from hard-cut matching: a missing/unplanned
detector result is inconclusive. The reported color comparison is on
pre-transition shots, not post-overlay pixels. The values are not a style
percentage, blind human assessment, or guarantee of aesthetic similarity.
Framing, source content, title/font and transition selection remain separate
from this color correction; they are not automatically fixed by the new
pass. Existing timing, source range, motion, aspect ratio, overlay and
soundtrack choices are retained. No network calls are made by review itself.

Reference URLs request video-only streams, not soundtrack downloads. If
TikTok does not offer a separate video-only stream, supply a reference file
you have the right to use. Reference soundtrack mode requires a file supplied
by you; original footage or mute remains available with URL references.

Design reference: Cutscene's [reference comparison documentation](https://github.com/BryceOB13/cutscene/blob/f1b011dd253f25dcd2048ab1198321e6c3de7fa5/docs/reference-edits.md)
and MIT notice in `third_party/cutscene/`. Lome's public description
motivated the closed-loop workflow; no proprietary code/assets were used.
