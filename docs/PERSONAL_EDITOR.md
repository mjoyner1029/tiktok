# Reference Cut: the personal editor

Feed it a public TikTok link or a local reference video, then drop in your
original clips. The reference is a template, not a source of output footage.

## Run it on your Mac

From the repository root, with Python 3.10+ and Homebrew available:

```sh
brew install ffmpeg yt-dlp
python3 -m tiktok_engine.personal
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
3. Keep your clip audio, mute it, or opt into the reference soundtrack if you
   have the rights. Choose **Fill** for a center-cropped edit or **Fit** to keep
   the full source frame. Then click **Create edit**.
4. Preview and download the MP4 or find the rendered file in
   `~/Personal Video Edits`. On a reference with few detected cuts, try **More
   cuts**; on fast movement or flashes that produce false cuts, try **Fewer cuts**.

## What gets matched

The editor detects hard cuts and uses their shot lengths as the output timeline,
rounded to 30 fps. It uses the reference's shape and makes conservative
per-shot brightness/saturation adjustments. It spreads the selected windows
across your clips, without looping or repeating source time. With contiguous
clips from one source and **Fill**, it can use a small alternating punch-in so
the edit doesn't just reproduce a continuous take. It doesn't select footage
based on story or subjects, copy the reference's text or graphics, generate
captions, or reproduce custom effects, transitions, or camera motion. Pacing
follows detected cuts, not independent beat detection; timing is approximate
when a cut is ambiguous or shorter than about a quarter second.

The server binds only to `127.0.0.1`. The browser uploads files to the local
process, not a cloud service. Only public reference links trigger a network
request; your footage and MP4s are not sent to TikTok or an AI provider.
Inputs and intermediate files are temporary; successful MP4s stay on disk.
This is not a public deployment profile. Don't reverse-proxy it or expose it
to other computers.

## Run the offline checks

```sh
python3 -m unittest discover -s tests_personal -v
```

The integration tests send generated reference and source clips through the
local HTTP entry point and check timing, aspect ratio, audio routing and video
seeking. The URL path uses a mocked download in automated tests; TikTok access
depends on the link and its availability when you run it.
