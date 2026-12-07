# FilmCraft portions used by Reference Cut

Upstream: [storytold/filmcraft at 8a88f54](https://github.com/storytold/filmcraft/tree/8a88f5472f02d365dba664c569a45f097b02187f).
Copyright (c) 2026 ArtCraft Team and the FilmCraft contributors.
These adaptations use the upstream MIT license, reproduced in [LICENSE-MIT](LICENSE-MIT).

- [color_match.rs](https://github.com/storytold/filmcraft/blob/8a88f5472f02d365dba664c569a45f097b02187f/crates/render/src/color_match.rs):
  adapted Oklab conversion, tonal weighting, skin-likelihood weighting, and
  color statistics. Reference Cut uses a smaller bounded fitting routine and
  generates a local SDR LUT; it does not use FilmCraft's full grader or solver.
- [transitions/legacy.rs](https://github.com/storytold/filmcraft/blob/8a88f5472f02d365dba664c569a45f097b02187f/crates/render/src/transitions/legacy.rs):
  adapted spatial wipe masks and linear-light compositing. Reference Cut adds
  its own wipe detection and duration-preserving render path.

The color and legacy wipe adaptations are in `tiktok_engine/personal_filmcraft.py`.
- [transitions/lights.rs](https://github.com/storytold/filmcraft/blob/8a88f5472f02d365dba664c569a45f097b02187f/crates/render/src/transitions/lights.rs)
  and [transitions.rs](https://github.com/storytold/filmcraft/blob/8a88f5472f02d365dba664c569a45f097b02187f/crates/render/src/transitions.rs):
  adapted cross-zoom easing and scale, directional blur shifts, the mid-cut
  blend envelope, and radial and directional sampling in
  `tiktok_engine/personal_motion_fx.py`. This software renderer caps the number
  of samples and feeds time-varying clip frames; reference detection is local
  Reference Cut code, not a port of a FilmCraft detector.

No FilmCraft branding, assets, executables, or network service are bundled.
