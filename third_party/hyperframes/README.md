# HyperFrames algorithm adaptations

Source: [heygen-com/hyperframes](https://github.com/heygen-com/hyperframes/tree/f1670404f02f508c6120d857bc8d0a2b959a3ec8).
Copyright 2026 HeyGen, Inc., Apache License 2.0 (full [LICENSE](LICENSE)).
The checked upstream tree contained no root NOTICE file.

- [colorGradingCurves.ts](https://github.com/heygen-com/hyperframes/blob/f1670404f02f508c6120d857bc8d0a2b959a3ec8/packages/core/src/colorGradingCurves.ts):
  one-sided endpoint slopes, weighted harmonic interior slopes and cubic
  Hermite segment evaluation are ported to NumPy in
  `tiktok_engine/personal_hyperframes.py`. The original API and dependencies
  are not bundled. The editor evaluates this curve alongside its previous
  linear fit and keeps the lower measured palette/tone error, with the
  existing skin-hue constraint.
- [shader registry: sdf-iris](https://github.com/heygen-com/hyperframes/blob/f1670404f02f508c6120d857bc8d0a2b959a3ec8/packages/shader-transitions/src/shaders/registry.ts):
  adapted radial signed distance and smoothstep reveal into a CPU mask.
  This is not the full shader: glow is omitted, radius is normalized to
  the canvas corners, direction supports opening and closing, and exact
  endpoint frames are preserved. An independently implemented reference
  detector demands a progressively expanding or contracting circular
  boundary and lower spatial error than a global dissolve. The main
  renderer composites only moving frames from the user's source clips.

The existing FFmpeg pipeline stays the default, no Node/Chromium, API keys
or external media are needed. No HyperFrames demos, audio, or assets are
included. The adapted code is explicitly labeled in the source.

## Tesseract review

The public Mirage Tesseract repository, revision
[7620309889e66a1e8b73cb812ee2806f9b977291](https://github.com/mirage-hq/Tesseract/tree/7620309889e66a1e8b73cb812ee2806f9b977291),
uses custom [terms](https://github.com/mirage-hq/Tesseract/blob/7620309889e66a1e8b73cb812ee2806f9b977291/LICENSE)
rather than a permissive open-source engine license. Section 2.2.2
restricts reuse to improve a competing substitute, including copying or
modifying the plugin. No Tesseract source, skills, CLI, assets or binary
were copied or integrated. Its use as a separate editor is outside this
change. References to Tesseract are informational only.
