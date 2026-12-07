# Reference Cut: the personal editor

Feed it a public TikTok link or a local reference video, then drop in your
original clips. The reference is a template, not a source of output footage.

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

1. Paste a public TikTok share link (including `tiktok.com/t/…`, `vm.tiktok.com/…`
   and `vt.tiktok.com/…`) or a direct TikTok video URL. Or drop in one or more
   reference files and select the one you want to match. If a pasted link can't
   be fetched, clear it and use a local copy you have permission to use. The
   editor doesn't use TikTok credentials, bypass a restriction, or post back.
2. Drop in the clips you shot. Use 1–24 clips; plan to supply more footage than
   the reference's length, including continuous clips that are at least as long
   as its longest shot. The combined upload is capped at 4 GiB, the reference
   at 3 minutes, and each source clip at 30 minutes. Common phone MP4/MOV and
   WebM files are supported.
3. Keep your footage’s frame shape or choose **Vertical (9:16)**, **Horizontal**,
   **Square**, or **Match the reference shape**. Frame shape is independent of
   the style source. Keep your clip audio, mute it, or opt into the reference soundtrack if you
   have the rights. Choose **Fill** for a center-cropped edit or **Fit** to keep
   the full source frame. Then click **Create edit**.
4. Preview and download the MP4 or find the rendered file in
   `~/Personal Video Edits`. On a reference with few detected cuts, try **More
   cuts**; on fast movement or flashes that produce false cuts, try **Fewer cuts**.

To try a different style, click **Replace reference (keep my clips)** and
paste a different TikTok link or select a different file. You can keep the same
source clips and settings, except the old font override is cleared. Each render reanalyzes the currently selected
reference; no earlier fingerprint or lettering is reused.

## Choose the length independently

The browser starts in **Automatic from my footage**: it aims for about
two-thirds of your usable footage, up to one minute. Choose **Set a custom
length** for any length from 0.25 to 180 seconds, or **Match the reference
length** if timing the output to the original matters. The editor does not
repeat footage to reach a target. If your clips cannot cover a custom length,
it asks for more footage or a shorter target.

Shorter edits sample the reference's shot rhythm; longer edits reuse its
rhythm as a pattern on fresh source segments, not by looping the reference.
The reference's look, framing, and supported transitions are still applied.
If you select **Use reference audio**, the soundtrack stays at its original
speed. Shorter edits trim it, and longer edits have silence after it ends.
Use **Match the reference length** to preserve the original soundtrack timing.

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
  cues and actually renders supported effects with your footage. A separate detector can restore short in-shot exposure flashes without inserting more cuts. Wipes and cross-dissolve blending use adapted FilmCraft render math. If a boundary
  is unclassified, the report marks that it fell back to a cut.
- **Color:** Uses [adapted FilmCraft code](../third_party/filmcraft/README.md)
  to compare shadows, midtones and highlights in Oklab. It grades the shot
  only if the measured color match improves and reduces the cast on pixels
  likely to be skin tones. It approximates an SDR look, not an original
  grading preset or an exact LUT.
- **Framing and movement:** Looks for similar shot scale and movement across the
  sequence, using different moments within each source clip. **Fill** adjusts crop placement with a visual saliency cue and
  applies inferred pan/zoom when the reference shows coherent frame movement.
  **Fit** preserves the entire frame and disables added pan/zoom. Rules-only mode doesn't infer subjects or story. Optional local AI uses
  visual cues to order the available footage.
- **Graphics:** Detects one supported layout: persistent paired viewfinder
  labels across changing shots. It measures how wide and heavy the lettering looks,
  then approximates it with bundled Archivo Black. Supply your own TTF or OTF in
  **Overlay font file** if you have the original face. It rebuilds the HUD using original graphic
  elements, generic `REC` and your own label instead of copying the reference's
  pixels or wording. Leave the label as `CLIP` or change it before rendering.
- **Timing and audio:** Uses the reference cut rhythm at 30 fps and renders
  effects inside the timeline without reducing its length. You can opt into
  the reference soundtrack; otherwise its music and effects aren't copied.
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
