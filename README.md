# Overlay Remover

An offline Python CLI and desktop GUI tool for removing semi-transparent image and video overlays from MP4 files while preserving the original resolution, frame rate, and audio stream.

![Before and after synthetic demo](assets/demo_before_after.png)

*Generated from synthetic geometric shapes blended with a semi-transparent overlay using `scripts/make_demo_preview.py`.*

## Features and Algorithm Overview

Overlay Remover runs 100% offline with zero cloud APIs or model downloads:

1. **Still Image Overlays (`still`)**: Removes static watermarks, textures, logos, or light leaks baked over moving footage using a gradient-domain DCT-II Neumann Poisson solver (with panning-slope bias removal) paired with headroom-safe inverse blending (`alpha`, `screen`, or `additive`).
2. **Moving Video Overlays (`video`)**: Removes semi-transparent video-on-video blends (such as moving light streaks or a second translucent clip) using two-pass luminance-coherent multi-hop and global-keyframe DIS optical flow with forward-backward cycle consistency, structure/chromaticity gating, and confidence-weighted quantile or mean aggregation.
3. **Automatic Detection (`auto`)**: Samples frames to classify the overlay as `still` or `video`, detect bright-skewed vs balanced moving overlays, infer the blend model (`alpha`, `screen`, or `additive`), and estimate overlay opacity automatically.
4. **Audio Preservation and ROI Support**: Encodes cleaned video via FFmpeg (`libx264`, `crf=16`, `yuv420p`, `-movflags +faststart`), copies MP4-compatible audio streams verbatim (`-c:a copy`) or falls back to AAC re-encoding (`-c:a aac -b:a 192k`) for non-MP4 codecs like PCM, and supports feathered Region of Interest (ROI) cleanup so pixels outside the ROI are left unprocessed.

## Installation

### Prerequisites

- Python 3.10+
- FFmpeg and `ffprobe` on `PATH`
  - **Ubuntu / Debian**: `sudo apt-get install ffmpeg`
  - **macOS (Homebrew)**: `brew install ffmpeg`
  - **Windows**: `winget install Gyan.FFmpeg` or `choco install ffmpeg`

### Install from Source

```bash
git clone https://github.com/alazlam-labs/overlay-remover.git
cd overlay-remover
pip install -e .
```

Or install runtime dependencies directly:

```bash
pip install -r requirements.txt
```

Optional extras:

- `pip install -e ".[gui]"` adds Pillow (`PIL`) for Lanczos preview scaling in the GUI (falls back automatically to built-in Tk PPM rendering if absent).
- `pip install -e ".[dev]"` installs `pytest` for running the test suite.
- PyTorch (ROCm or CUDA), if already installed in your Python environment, accelerates the quantile aggregation step in `video` mode when `--device auto` or `--device gpu` is selected (falls back to CPU if PyTorch or a GPU is unavailable).

## Memory and Format Notes

- **Moving video mode RAM usage**: `video` mode buffers all decoded frames in RAM for multi-hop optical-flow alignment. It is intended for short clips or clips that fit comfortably in memory. For long 1080p+ clips, trim the segment first or restrict processing with `--roi`.
- **Color depth**: OpenCV decodes frames as 8-bit BGR, so 10-bit or HDR sources are exported as 8-bit SDR H.264.
- **Custom FFmpeg location**: If `ffmpeg` or `ffprobe` is not on `PATH`, set `OVERLAY_REMOVER_FFMPEG` and `OVERLAY_REMOVER_FFPROBE` environment variables to their executable paths.

## CLI Usage

Once installed with `pip install -e .`, invoke `overlay-remover` directly (or `python -m overlay_remover` from the repository root; on Windows you can also use `.\run_cli.bat`).

### Automatic Removal

If `-o` is omitted, the output defaults to `<stem>_cleaned.mp4` beside the input file:

```bash
overlay-remover input.mp4 -o output_cleaned.mp4
```

### Inspect Overlay Profile Only

```bash
overlay-remover input.mp4 --analyze-only
overlay-remover input.mp4 --analyze-only --json
```

### Manual Mode, Blend, Opacity, Strength, and Temporal Window

```bash
overlay-remover input.mp4 -o cleaned.mp4 --mode video --blend alpha --opacity 0.40 --strength 1.0 --window 15
```

### Region of Interest (ROI) Cleanup

Restrict overlay removal to a rectangle `x,y,w,h` in pixels (cosine-feathered boundary; pixels outside the ROI are left unprocessed):

```bash
overlay-remover input.mp4 -o cleaned.mp4 --roi 100,60,480,260
```

### Single-Frame Preview Export

Render a single 0-based frame index to PNG, optionally with a Before | After side-by-side comparison:

```bash
overlay-remover input.mp4 --preview-frame 48 --preview-out preview_f48.png --side-by-side
```

### Strip Audio or Force CPU

```bash
overlay-remover input.mp4 -o cleaned_silent.mp4 --no-audio --device cpu
```

### CLI Flag Reference

| Flag | Default | Description |
| --- | --- | --- |
| `-o`, `--output` | `<stem>_cleaned.mp4` | Output MP4 path |
| `--mode` | `auto` | Overlay type: `auto`, `still`, or `video` |
| `--blend` | `auto` | Blend model: `auto`, `alpha`, `screen`, or `additive` |
| `--opacity` | auto | Manual overlay opacity (`0.01` to `0.95`, recommended `0.05` to `0.90`; solver clamps effective opacity to `0.92` in still mode and `0.90` in video mode) |
| `--strength` | `1.0` | Removal strength multiplier (`0.0` to `2.0`, recommended `0.0` to `1.5`) |
| `--roi` | full frame | Region of interest as `x,y,w,h` (must overlap frame by at least `8x8` pixels) |
| `--window` | `15` | Temporal window size (`>= 5`) for `video` mode; even values are automatically rounded up to odd |
| `--no-audio` | off | Omit original audio stream from output |
| `--analyze-only` | off | Probe video and detect overlay profile without encoding |
| `--preview-frame` | none | Render a single 0-based frame index to PNG |
| `--preview-out` | `<stem>_preview_f<N>.png` | Output PNG path for `--preview-frame` |
| `--side-by-side` | off | Save Before \| After side-by-side PNG with `--preview-frame` |
| `--device` | `auto` | Compute device for `video` quantile step: `auto`, `cpu`, or `gpu` (falls back to CPU if unavailable) |
| `--json` | off | Print final report as JSON |
| `-q`, `--quiet` | off | Suppress progress output |

## GUI Usage

Launch the Tkinter desktop interface:

```bash
overlay-remover-gui
```

Or pre-load an MP4 directly:

```bash
overlay-remover-gui path/to/video.mp4
```

On Windows, `.\run_gui.bat` launches `pythonw -m overlay_remover.gui` without opening a console window.

### GUI Workflow

1. **Select Input MP4**: Click **Browse...** to load a video. The header badge displays resolution, FPS, duration, and audio codec, and the output path auto-fills to `<stem>_cleaned.mp4`.
2. **Auto-Analyze**: Click **Auto-Analyze** to inspect the clip in a background thread and show detected overlay type, blend mode, estimated opacity, confidence, and summary.
3. **Preview and Tune**:
   - Switch between **Side-by-Side** and **Split Slider** views.
   - Drag the frame scrubber and click **Update Preview** to inspect frames quickly using the shared preview cache.
   - Click and drag directly on the **Before** preview to set a Region of Interest (ROI). Click **Clear Region** to return to full-frame cleanup.
   - Leave **Overlay Type**, **Blend Mode**, and **Auto Opacity** on Auto for one-click removal, or override manually (`Opacity` 0.05 to 0.85, `Strength` 0.20 to 1.50, `Temporal Window` 5 to 31 odd for video mode).
4. **Export**: Click **Remove Overlay** to process the full video with live progress and a **Cancel** button.

## Tips for Best Results

- **Start with Auto**: Run **Auto-Analyze** (or `--analyze-only`) first to inspect the detected type, blend mode, and estimated opacity before making manual overrides.
- **Tune Strength gently**: Values between `0.85` and `1.15` usually suppress overlays cleanly without crushing shadows or blowing out highlights.
- **Match the Blend Mode**: Semi-transparent tinted layers and dark-backed light streaks are often `alpha`; pure bright flares and glows on black are often `screen` or `additive`.
- **Use ROI for localized overlays**: If the overlay only covers a corner logo, watermark, or banner, selecting an ROI keeps all pixels outside the region untouched.
- **Tune Temporal Window for moving overlays**: Shorter windows (`7` to `11`) adapt faster when the primary subject moves rapidly; larger windows (`15` to `25`) suppress slower-moving overlays more cleanly.

## Running Tests

```bash
pytest -v
```

To regenerate the synthetic README preview image:

```bash
python scripts/make_demo_preview.py
```

## License

MIT License. See [LICENSE](LICENSE).
