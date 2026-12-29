#!/usr/bin/env python3
"""Generate a deterministic synthetic before/after preview image for the README.

Creates a synthetic panning geometric scene blended with a semi-transparent
still overlay, runs `overlay_remover.preview_frame` in `auto` mode, and writes
a labeled side-by-side comparison to `assets/demo_before_after.png`.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from overlay_remover import RemovalConfig, preview_frame  # noqa: E402

CREATION_FLAGS = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def build_synthetic_scene(
    width: int = 440,
    height: int = 260,
    num_frames: int = 48,
) -> list[np.ndarray]:
    """Generate a deterministic panning geometric scene with moving shapes."""
    rng = np.random.default_rng(2026)
    canvas_w = width * 2 + 160
    canvas_h = height * 2 + 100

    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    base = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    base[..., 0] = 58 + 42 * np.sin(xx * 0.018) + 22 * np.cos(yy * 0.028)
    base[..., 1] = 88 + 48 * np.cos(xx * 0.014 + yy * 0.019) + 18 * np.sin(yy * 0.04)
    base[..., 2] = 104 + 50 * np.sin(xx * 0.012 - yy * 0.017) + 24 * np.cos(xx * 0.032)

    for _ in range(55):
        cx = int(rng.integers(30, canvas_w - 30))
        cy = int(rng.integers(30, canvas_h - 30))
        rx = int(rng.integers(16, 54))
        ry = int(rng.integers(14, 44))
        color = tuple(int(c) for c in rng.integers(35, 225, size=3))
        cv2.rectangle(base, (cx - rx, cy - ry), (cx + rx, cy + ry), color, -1)

    for _ in range(45):
        cx = int(rng.integers(30, canvas_w - 30))
        cy = int(rng.integers(30, canvas_h - 30))
        rad = int(rng.integers(10, 34))
        color = tuple(int(c) for c in rng.integers(30, 230, size=3))
        cv2.circle(base, (cx, cy), rad, color, -1)

    base = cv2.GaussianBlur(base, (5, 5), 1.1)
    noise = rng.normal(0.0, 3.0, size=base.shape).astype(np.float32)
    base = np.clip(base + noise, 16, 236).astype(np.uint8)

    frames: list[np.ndarray] = []
    for t in range(num_frames):
        ox = int(16 + t * 6.0)
        oy = int(16 + 34 * (0.5 + 0.5 * math.sin(t * 0.14)))
        crop = base[oy : oy + height, ox : ox + width].copy()

        # Moving foreground badge
        fx = int(56 + (width - 112) * (t / max(num_frames - 1, 1)))
        fy = int(height * 0.56 + 26 * math.cos(t * 0.20))
        cv2.circle(crop, (fx, fy), 26, (38, 128, 215), -1, cv2.LINE_AA)
        cv2.circle(crop, (fx, fy), 14, (238, 238, 244), -1, cv2.LINE_AA)
        cv2.circle(crop, (fx, fy), 6, (42, 62, 165), -1, cv2.LINE_AA)
        frames.append(crop)
    return frames


def build_synthetic_overlay(width: int, height: int) -> np.ndarray:
    """Create a deterministic geometric semi-transparent overlay pattern."""
    overlay = np.full((height, width, 3), 24, dtype=np.uint8)

    # Diagonal stripes
    for offset in range(-height, width + height, 42):
        cv2.line(overlay, (offset, 0), (offset - height, height), (215, 225, 240), 5, cv2.LINE_AA)

    # Central geometric emblem
    cx, cy = width // 2, height // 2
    cv2.circle(overlay, (cx, cy), 58, (245, 235, 190), 4, cv2.LINE_AA)
    cv2.rectangle(overlay, (cx - 125, cy - 26), (cx + 125, cy + 26), (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(
        overlay,
        "OVERLAY",
        (cx - 88, cy + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    return overlay


def encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 24) -> None:
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
    proc = subprocess.run(cmd, input=raw, capture_output=True, creationflags=CREATION_FLAGS)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace"))


def compose_comparison(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    h, w = before.shape[:2]
    header_h = 34
    divider_w = 4
    canvas = np.full((h + header_h, w * 2 + divider_w, 3), 26, dtype=np.uint8)

    canvas[header_h:, :w] = before
    canvas[header_h:, w + divider_w :] = after
    canvas[:, w : w + divider_w] = (72, 76, 86)

    cv2.putText(
        canvas,
        "Before (Synthetic Semi-Transparent Overlay)",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 238, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "After (Overlay Remover - Auto)",
        (w + divider_w + 12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (150, 235, 175),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    width, height, num_frames = 440, 260, 48
    alpha = 0.36
    clean_frames = build_synthetic_scene(width=width, height=height, num_frames=num_frames)
    overlay = build_synthetic_overlay(width=width, height=height).astype(np.float32)

    blended_frames = [
        np.clip((1.0 - alpha) * f.astype(np.float32) + alpha * overlay, 0, 255).astype(np.uint8)
        for f in clean_frames
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_mp4 = Path(tmp_dir) / "synthetic_demo.mp4"
        encode_mp4(blended_frames, tmp_mp4)
        orig, cleaned, info = preview_frame(str(tmp_mp4), 24, RemovalConfig(mode="auto"))

    comparison = compose_comparison(orig, cleaned)
    out_path = REPO_ROOT / "assets" / "demo_before_after.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), comparison):
        raise RuntimeError(f"Failed to write {out_path}")

    print(
        f"Wrote {out_path} (mode={info.get('mode')}, blend={info.get('blend_mode')}, "
        f"opacity={info.get('opacity', 0.0):.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
