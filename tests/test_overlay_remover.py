"""Automated test suite for the offline MP4 overlay-removal tool.

Runnable with either:
    pytest tests/test_overlay_remover.py
or:
    python -m unittest tests/test_overlay_remover.py
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ---------------------------------------------------------------------------
# Metrics & FFmpeg helpers
# ---------------------------------------------------------------------------

def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute PSNR (dB) between two uint8/float BGR images."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute mean SSIM across channels using standard Wang et al. parameters."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    if a.ndim == 2:
        a = a[..., None]
        b = b[..., None]

    scores = []
    for ch in range(a.shape[2]):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
        sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
        sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        scores.append(float(np.mean(ssim_map)))
    return float(np.mean(scores))


def ffprobe_json(video_path: Path | str) -> dict:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        creationflags=CREATION_FLAGS,
    )
    return json.loads(res.stdout)


def read_all_frames(video_path: Path | str) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def write_synthetic_mp4(
    frames_bgr: list[np.ndarray],
    output_path: Path,
    fps: int = 24,
    with_audio: bool = True,
) -> Path:
    """Encode BGR uint8 frames to H.264 MP4 with optional synthetic stereo 32kHz AAC audio."""
    h, w = frames_bgr[0].shape[:2]
    duration = len(frames_bgr) / float(fps)

    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]
    if with_audio:
        cmd += [
            "-f", "lavfi",
            "-i", f"sine=frequency=440:sample_rate=32000:duration={duration:.3f}",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:a", "aac",
            "-ac", "2",
            "-ar", "32000",
            "-b:a", "96k",
        ]
    cmd += [
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "14",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-shortest",
        str(output_path),
    ]
    raw_bytes = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames_bgr)
    res = subprocess.run(
        cmd,
        input=raw_bytes,
        capture_output=True,
        creationflags=CREATION_FLAGS,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}): {res.stderr.decode('utf-8', 'replace')}")
    return output_path


# ---------------------------------------------------------------------------
# Synthetic scene & overlay generators
# ---------------------------------------------------------------------------

def make_clean_moving_scene(
    width: int = 256,
    height: int = 160,
    num_frames: int = 48,
) -> list[np.ndarray]:
    """Generate a rich panning textured scene with moving shapes (ideal for still-overlay test)."""
    rng = np.random.default_rng(12345)
    canvas_w = width * 2 + 120
    canvas_h = height * 2 + 80

    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    base = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    # Multi-frequency smooth + textured natural-like background
    base[..., 0] = 55 + 45 * np.sin(xx * 0.025) + 25 * np.cos(yy * 0.035)
    base[..., 1] = 80 + 50 * np.cos(xx * 0.018 + yy * 0.022) + 20 * np.sin(yy * 0.05)
    base[..., 2] = 95 + 55 * np.sin(xx * 0.015 - yy * 0.02) + 25 * np.cos(xx * 0.04)

    # Add deterministic architectural/textured patches
    for _ in range(45):
        cx = int(rng.integers(20, canvas_w - 20))
        cy = int(rng.integers(20, canvas_h - 20))
        rx = int(rng.integers(12, 42))
        ry = int(rng.integers(10, 34))
        color = tuple(int(c) for c in rng.integers(30, 225, size=3))
        cv2.rectangle(base, (cx - rx, cy - ry), (cx + rx, cy + ry), color, -1)
    for _ in range(35):
        cx = int(rng.integers(20, canvas_w - 20))
        cy = int(rng.integers(20, canvas_h - 20))
        rad = int(rng.integers(8, 28))
        color = tuple(int(c) for c in rng.integers(25, 230, size=3))
        cv2.circle(base, (cx, cy), rad, color, -1)

    base = cv2.GaussianBlur(base, (5, 5), 1.0)
    noise = rng.normal(0, 4.0, size=base.shape).astype(np.float32)
    base = np.clip(base + noise, 15, 235).astype(np.uint8)

    frames: list[np.ndarray] = []
    for t in range(num_frames):
        ox = int(10 + t * 4.5)
        oy = int(10 + 28 * (0.5 + 0.5 * math.sin(t * 0.14)))
        crop = base[oy : oy + height, ox : ox + width].copy()

        # Moving foreground object (independent velocity)
        fx = int(35 + (width - 70) * (t / max(num_frames - 1, 1)))
        fy = int(height * 0.55 + 22 * math.cos(t * 0.22))
        cv2.ellipse(crop, (fx, fy), (26, 18), 0, 0, 360, (45, 115, 185), -1)
        cv2.circle(crop, (fx - 8, fy - 5), 4, (235, 235, 235), -1)
        cv2.circle(crop, (fx + 8, fy - 5), 4, (235, 235, 235), -1)
        frames.append(crop)
    return frames


def make_clean_subject_scene(
    width: int = 256,
    height: int = 160,
    num_frames: int = 48,
) -> list[np.ndarray]:
    """Generate a slow-moving subject scene (cat-like foreground on textured room) for moving-overlay tests."""
    rng = np.random.default_rng(67890)
    pad = 40
    canvas_w = width + pad * 2
    canvas_h = height + pad * 2

    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    room = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    room[..., 0] = 48 + 20 * np.sin(xx * 0.02) + 12 * np.cos(yy * 0.03)
    room[..., 1] = 68 + 24 * np.cos(xx * 0.015) + 15 * np.sin(yy * 0.025)
    room[..., 2] = 88 + 26 * np.sin(yy * 0.02)
    # Soft floor/wall boundary & subtle wall texture
    room[int(canvas_h * 0.62) :, :, 0] *= 0.78
    room[int(canvas_h * 0.62) :, :, 1] *= 0.85
    room[int(canvas_h * 0.62) :, :, 2] *= 0.92
    for x in range(20, canvas_w - 20, 44):
        cv2.line(room, (x, 0), (x, int(canvas_h * 0.62)), (65, 82, 102), 2)
    room = cv2.GaussianBlur(room, (3, 3), 0.8)
    room = np.clip(room + rng.normal(0, 2.5, size=room.shape), 12, 220).astype(np.uint8)

    frames: list[np.ndarray] = []
    for t in range(num_frames):
        # Gentle camera drift
        ox = int(pad + 10 * math.sin(t * 0.07))
        oy = int(pad + 4 * math.cos(t * 0.05))
        frame = room[oy : oy + height, ox : ox + width].copy()

        # Slow-moving furry-textured subject in the center
        cx = int(width * 0.5 + 8 * math.sin(t * 0.09))
        cy = int(height * 0.58 + 3 * math.sin(t * 0.12))
        cv2.ellipse(frame, (cx, cy + 16), (34, 24), 0, 0, 360, (60, 95, 138), -1)
        cv2.circle(frame, (cx, cy - 12), 22, (70, 110, 155), -1)
        # Ears
        pts_l = np.array([[cx - 18, cy - 22], [cx - 12, cy - 40], [cx - 3, cy - 28]], dtype=np.int32)
        pts_r = np.array([[cx + 18, cy - 22], [cx + 12, cy - 40], [cx + 3, cy - 28]], dtype=np.int32)
        cv2.fillPoly(frame, [pts_l, pts_r], (62, 98, 142))
        # Eyes & nose
        cv2.circle(frame, (cx - 8, cy - 14), 4, (50, 195, 125), -1)
        cv2.circle(frame, (cx + 8, cy - 14), 4, (50, 195, 125), -1)
        cv2.circle(frame, (cx - 8, cy - 14), 2, (15, 25, 20), -1)
        cv2.circle(frame, (cx + 8, cy - 14), 2, (15, 25, 20), -1)
        cv2.circle(frame, (cx, cy - 6), 3, (120, 110, 190), -1)
        frames.append(frame)
    return frames


def make_still_overlay(width: int, height: int) -> np.ndarray:
    """Create a realistic static photo/pattern overlay with bold colors & soft gradients."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ov = np.zeros((height, width, 3), dtype=np.float32)
    ov[..., 0] = 175 + 60 * np.sin(xx * 0.05 + yy * 0.03)
    ov[..., 1] = 130 + 80 * np.cos(xx * 0.04 - yy * 0.04)
    ov[..., 2] = 195 + 45 * np.sin(yy * 0.06)
    ov = np.clip(ov, 0, 255).astype(np.uint8)
    # Add diagonal stripes and a watermark-like emblem
    for offset in range(-height, width + height, 36):
        cv2.line(ov, (offset, 0), (offset - height // 2, height), (245, 225, 190), 5)
    cv2.circle(ov, (width // 2, height // 2), min(width, height) // 4, (250, 160, 90), 4)
    ov = cv2.GaussianBlur(ov, (3, 3), 0.7)
    return ov


def make_moving_streak_overlays(
    width: int,
    height: int,
    num_frames: int,
) -> list[np.ndarray]:
    """Generate fast-moving bright diagonal light-streak overlay frames."""
    overlays: list[np.ndarray] = []
    for t in range(num_frames):
        ov = np.zeros((height, width, 3), dtype=np.float32)
        # Multiple bright moving light streaks sweeping across the frame
        for k in range(3):
            phase = ((t * (11 + k * 4) + k * 95) % (width + height + 120)) - 60
            p1 = (int(phase), 0)
            p2 = (int(phase - height * 0.75), height)
            color = [
                (255, 225, 190),
                (200, 240, 255),
                (255, 200, 240),
            ][k]
            cv2.line(ov, p1, p2, color, 10 + k * 3, lineType=cv2.LINE_AA)
        # Moving bokeh glow orb
        gx = int((t * 15 + 40) % (width + 80) - 40)
        gy = int(height * 0.35 + 35 * math.sin(t * 0.35))
        cv2.circle(ov, (gx, gy), 18, (235, 245, 255), -1, lineType=cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (15, 15), 4.0)
        overlays.append(np.clip(ov, 0, 255).astype(np.uint8))
    return overlays


def apply_blend(
    base_bgr: np.ndarray,
    overlay_bgr: np.ndarray,
    alpha: float,
    blend_mode: str = "alpha",
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Apply alpha, screen, or additive blend of overlay onto base."""
    b = base_bgr.astype(np.float32) / 255.0
    o = overlay_bgr.astype(np.float32) / 255.0
    if blend_mode == "alpha":
        out = (1.0 - alpha) * b + alpha * o
    elif blend_mode == "screen":
        ao = np.clip(alpha * o, 0.0, 1.0)
        out = 1.0 - (1.0 - b) * (1.0 - ao)
    elif blend_mode == "additive":
        out = np.clip(b + alpha * o, 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported blend_mode: {blend_mode}")

    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    if roi is not None:
        x, y, w, h = roi
        res = base_bgr.copy()
        res[y : y + h, x : x + w] = out_u8[y : y + h, x : x + w]
        return res
    return out_u8


def evaluate_video_pair(
    clean_frames: list[np.ndarray],
    overlaid_frames: list[np.ndarray],
    cleaned_frames: list[np.ndarray],
    roi: tuple[int, int, int, int] | None = None,
) -> dict[str, float]:
    """Compute mean PSNR and SSIM for overlaid vs clean and cleaned vs clean."""
    n = min(len(clean_frames), len(overlaid_frames), len(cleaned_frames))
    # Sample evenly (up to 16 frames) for fast, representative evaluation
    indices = np.linspace(0, n - 1, min(n, 16), dtype=int)
    psnr_before, psnr_after = [], []
    ssim_before, ssim_after = [], []

    for idx in indices:
        c = clean_frames[idx]
        ov = overlaid_frames[idx]
        cl = cleaned_frames[idx]
        if roi is not None:
            x, y, w, h = roi
            c = c[y : y + h, x : x + w]
            ov = ov[y : y + h, x : x + w]
            cl = cl[y : y + h, x : x + w]
        psnr_before.append(compute_psnr(ov, c))
        psnr_after.append(compute_psnr(cl, c))
        ssim_before.append(compute_ssim(ov, c))
        ssim_after.append(compute_ssim(cl, c))

    return {
        "psnr_before": float(np.mean(psnr_before)),
        "psnr_after": float(np.mean(psnr_after)),
        "psnr_gain": float(np.mean(psnr_after) - np.mean(psnr_before)),
        "ssim_before": float(np.mean(ssim_before)),
        "ssim_after": float(np.mean(ssim_after)),
        "ssim_gain": float(np.mean(ssim_after) - np.mean(ssim_before)),
    }


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestOverlayRemover(unittest.TestCase):
    """Comprehensive automated QA suite for overlay_remover."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir_obj = tempfile.TemporaryDirectory(prefix="overlay_remover_tests_")
        cls.tmpdir = Path(cls.tmpdir_obj.name)

        cls.w, cls.h, cls.fps, cls.nframes = 256, 160, 24, 48

        # 1. Synthetic still-image overlay datasets (alpha, screen, additive + no-audio)
        cls.clean_moving = make_clean_moving_scene(cls.w, cls.h, cls.nframes)
        cls.still_ov = make_still_overlay(cls.w, cls.h)

        cls.still_alpha_frames = [
            apply_blend(f, cls.still_ov, 0.38, "alpha") for f in cls.clean_moving
        ]
        cls.still_alpha_mp4 = write_synthetic_mp4(
            cls.still_alpha_frames, cls.tmpdir / "still_alpha.mp4", fps=cls.fps, with_audio=True
        )
        cls.still_alpha_decoded = read_all_frames(cls.still_alpha_mp4)

        cls.still_no_audio_mp4 = write_synthetic_mp4(
            cls.still_alpha_frames, cls.tmpdir / "still_no_audio.mp4", fps=cls.fps, with_audio=False
        )

        cls.still_screen_frames = [
            apply_blend(f, cls.still_ov, 0.38, "screen") for f in cls.clean_moving
        ]
        cls.still_screen_mp4 = write_synthetic_mp4(
            cls.still_screen_frames, cls.tmpdir / "still_screen.mp4", fps=cls.fps, with_audio=True
        )
        cls.still_screen_decoded = read_all_frames(cls.still_screen_mp4)

        cls.still_additive_frames = [
            apply_blend(f, cls.still_ov, 0.35, "additive") for f in cls.clean_moving
        ]
        cls.still_additive_mp4 = write_synthetic_mp4(
            cls.still_additive_frames, cls.tmpdir / "still_additive.mp4", fps=cls.fps, with_audio=True
        )
        cls.still_additive_decoded = read_all_frames(cls.still_additive_mp4)

        # ROI-only overlaid clip (overlay applied inside central rectangle only)
        cls.roi_box = (64, 32, 128, 96)
        cls.still_roi_frames = [
            apply_blend(f, cls.still_ov, 0.40, "alpha", roi=cls.roi_box) for f in cls.clean_moving
        ]
        cls.still_roi_mp4 = write_synthetic_mp4(
            cls.still_roi_frames, cls.tmpdir / "still_roi.mp4", fps=cls.fps, with_audio=True
        )
        cls.still_roi_decoded = read_all_frames(cls.still_roi_mp4)

        # 2. Synthetic moving video-on-video light-streak blend (38% alpha & screen)
        cls.clean_subject = make_clean_subject_scene(cls.w, cls.h, cls.nframes)
        cls.streak_ovs = make_moving_streak_overlays(cls.w, cls.h, cls.nframes)

        cls.video_alpha_frames = [
            apply_blend(b, o, 0.38, "alpha")
            for b, o in zip(cls.clean_subject, cls.streak_ovs)
        ]
        cls.video_alpha_mp4 = write_synthetic_mp4(
            cls.video_alpha_frames, cls.tmpdir / "video_streak_alpha.mp4", fps=cls.fps, with_audio=True
        )
        cls.video_alpha_decoded = read_all_frames(cls.video_alpha_mp4)

        cls.video_screen_frames = [
            apply_blend(b, o, 0.40, "screen")
            for b, o in zip(cls.clean_subject, cls.streak_ovs)
        ]
        cls.video_screen_mp4 = write_synthetic_mp4(
            cls.video_screen_frames, cls.tmpdir / "video_streak_screen.mp4", fps=cls.fps, with_audio=True
        )
        cls.video_screen_decoded = read_all_frames(cls.video_screen_mp4)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir_obj.cleanup()

    def _run_cli(self, args: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-m", "overlay_remover"] + args
        res = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            creationflags=CREATION_FLAGS,
        )
        if expect_ok and res.returncode != 0:
            self.fail(
                f"CLI failed (rc={res.returncode})\nCMD: {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res

    # ------------------------------------------------------------------
    # 1. Synthetic still-image overlay removal + metadata & audio check
    # ------------------------------------------------------------------
    def test_01_still_image_overlay_removal_and_preservation(self) -> None:
        from overlay_remover import RemovalConfig, detect_overlay_profile, probe_video, process_video

        profile = detect_overlay_profile(str(self.still_alpha_mp4))
        self.assertIn("mode", profile)
        self.assertIn("blend_mode", profile)
        self.assertIn("opacity", profile)
        self.assertIn("confidence", profile)
        self.assertIn("summary", profile)

        out_path = self.tmpdir / "still_alpha_out.mp4"
        cfg = RemovalConfig(mode="auto", blend_mode="auto", opacity=None, preserve_audio=True)
        stats = process_video(str(self.still_alpha_mp4), str(out_path), cfg)

        self.assertTrue(out_path.exists(), "Output MP4 was not created")
        self.assertFalse(stats.get("cancelled", False))
        self.assertTrue(stats.get("audio_preserved", False))
        self.assertEqual(stats.get("frames_processed"), self.nframes)

        # Verify metadata via probe_video & ffprobe
        in_meta = probe_video(str(self.still_alpha_mp4))
        out_meta = probe_video(str(out_path))
        self.assertEqual(out_meta["width"], in_meta["width"])
        self.assertEqual(out_meta["height"], in_meta["height"])
        self.assertAlmostEqual(out_meta["fps"], in_meta["fps"], delta=0.1)
        self.assertTrue(out_meta["has_audio"])

        probe = ffprobe_json(out_path)
        audio_streams = [s for s in probe["streams"] if s.get("codec_type") == "audio"]
        self.assertEqual(len(audio_streams), 1, "Audio stream must be preserved")
        self.assertEqual(audio_streams[0].get("codec_name"), "aac")

        # Verify significant PSNR/SSIM improvement over overlaid input
        cleaned_frames = read_all_frames(out_path)
        self.assertEqual(len(cleaned_frames), self.nframes)
        metrics = evaluate_video_pair(self.clean_moving, self.still_alpha_decoded, cleaned_frames)
        print(
            f"\n[still_alpha] PSNR: {metrics['psnr_before']:.2f} -> {metrics['psnr_after']:.2f} dB "
            f"(+{metrics['psnr_gain']:.2f} dB) | SSIM: {metrics['ssim_before']:.4f} -> {metrics['ssim_after']:.4f} "
            f"(+{metrics['ssim_gain']:.4f})"
        )
        self.assertGreater(metrics["psnr_gain"], 2.0, f"Expected >2.0 dB PSNR gain, got {metrics}")
        self.assertGreater(metrics["ssim_gain"], 0.03, f"Expected >0.03 SSIM gain, got {metrics}")

    # ------------------------------------------------------------------
    # 2. Synthetic moving video-on-video light-streak blend
    # ------------------------------------------------------------------
    def test_02_moving_video_overlay_removal(self) -> None:
        from overlay_remover import RemovalConfig, process_video

        out_path = self.tmpdir / "video_streak_out.mp4"
        cfg = RemovalConfig(mode="video", blend_mode="auto", opacity=None, temporal_window=15, preserve_audio=True)
        stats = process_video(str(self.video_alpha_mp4), str(out_path), cfg)

        self.assertTrue(out_path.exists())
        self.assertFalse(stats.get("cancelled", False))
        self.assertTrue(stats.get("audio_preserved", False))

        cleaned_frames = read_all_frames(out_path)
        self.assertEqual(len(cleaned_frames), self.nframes)
        metrics = evaluate_video_pair(self.clean_subject, self.video_alpha_decoded, cleaned_frames)

        # Measure overlay energy suppression specifically on pixels where the moving overlay is active
        before_err_list, after_err_list = [], []
        for idx in range(4, self.nframes - 4, 2):
            ov_mask = np.max(self.streak_ovs[idx], axis=2) > 40
            if not np.any(ov_mask):
                continue
            c = self.clean_subject[idx].astype(np.float32)
            ov = self.video_alpha_decoded[idx].astype(np.float32)
            cl = cleaned_frames[idx].astype(np.float32)
            before_err_list.append(float(np.mean((ov[ov_mask] - c[ov_mask]) ** 2)))
            after_err_list.append(float(np.mean((cl[ov_mask] - c[ov_mask]) ** 2)))

        energy_before = float(np.mean(before_err_list))
        energy_after = float(np.mean(after_err_list))
        suppression = 1.0 - (energy_after / max(energy_before, 1e-6))

        print(
            f"\n[video_streak_alpha] PSNR: {metrics['psnr_before']:.2f} -> {metrics['psnr_after']:.2f} dB "
            f"(+{metrics['psnr_gain']:.2f} dB) | SSIM: {metrics['ssim_before']:.4f} -> {metrics['ssim_after']:.4f} "
            f"(+{metrics['ssim_gain']:.4f}) | overlay energy suppression: {suppression * 100:.1f}%"
        )
        self.assertGreater(metrics["psnr_gain"], 1.5, f"Expected meaningful PSNR gain, got {metrics}")
        self.assertGreater(metrics["ssim_gain"], 0.01, f"Expected SSIM improvement, got {metrics}")
        self.assertGreater(suppression, 0.35, f"Expected >35% overlay energy suppression, got {suppression:.2%}")

    # ------------------------------------------------------------------
    # 3. Manual CLI overrides: --opacity, --roi, --blend, --no-audio, --preview-frame, --analyze-only
    # ------------------------------------------------------------------
    def test_03_cli_opacity_and_blend_modes(self) -> None:
        cases = [
            ("alpha", self.still_alpha_mp4, self.still_alpha_decoded, "0.38"),
            ("screen", self.still_screen_mp4, self.still_screen_decoded, "0.38"),
            ("additive", self.still_additive_mp4, self.still_additive_decoded, "0.35"),
        ]
        for blend, src_mp4, src_decoded, op_str in cases:
            with self.subTest(blend=blend):
                out_mp4 = self.tmpdir / f"cli_{blend}.mp4"
                self._run_cli([
                    str(src_mp4),
                    "-o", str(out_mp4),
                    "--mode", "still",
                    "--blend", blend,
                    "--opacity", op_str,
                ])
                self.assertTrue(out_mp4.exists())
                cleaned = read_all_frames(out_mp4)
                metrics = evaluate_video_pair(self.clean_moving, src_decoded, cleaned)
                print(
                    f"\n[cli blend={blend}] PSNR: {metrics['psnr_before']:.2f} -> {metrics['psnr_after']:.2f} dB "
                    f"(+{metrics['psnr_gain']:.2f} dB) | SSIM: {metrics['ssim_before']:.4f} -> {metrics['ssim_after']:.4f}"
                )
                self.assertGreater(metrics["psnr_gain"], 1.5, f"blend={blend} failed to improve PSNR: {metrics}")

    def test_04_cli_roi_preserves_outside_pixels(self) -> None:
        x, y, w, h = self.roi_box
        out_mp4 = self.tmpdir / "cli_roi_out.mp4"
        self._run_cli([
            str(self.still_roi_mp4),
            "-o", str(out_mp4),
            "--mode", "still",
            "--blend", "alpha",
            "--opacity", "0.40",
            "--roi", f"{x},{y},{w},{h}",
        ])
        self.assertTrue(out_mp4.exists())
        cleaned = read_all_frames(out_mp4)
        self.assertEqual(len(cleaned), self.nframes)

        # Inside ROI (shrunk slightly to avoid feather border) should improve significantly
        inner_roi = (x + 12, y + 12, w - 24, h - 24)
        inside_metrics = evaluate_video_pair(self.clean_moving, self.still_roi_decoded, cleaned, roi=inner_roi)

        # Outside ROI (with 20px margin outside the ROI box) should remain untouched
        margin = 20
        outside_mask = np.ones((self.h, self.w), dtype=bool)
        outside_mask[max(0, y - margin) : min(self.h, y + h + margin), max(0, x - margin) : min(self.w, x + w + margin)] = False

        outside_diffs = []
        for idx in range(0, self.nframes, 4):
            diff = np.abs(cleaned[idx].astype(np.float32) - self.still_roi_decoded[idx].astype(np.float32))
            outside_diffs.append(float(np.mean(diff[outside_mask])))
        mean_outside_diff = float(np.mean(outside_diffs))

        print(
            f"\n[cli roi] Inside PSNR: {inside_metrics['psnr_before']:.2f} -> {inside_metrics['psnr_after']:.2f} dB "
            f"(+{inside_metrics['psnr_gain']:.2f} dB) | Outside mean abs diff: {mean_outside_diff:.3f}"
        )
        self.assertGreater(inside_metrics["psnr_gain"], 2.0, f"ROI interior not cleaned: {inside_metrics}")
        self.assertLess(mean_outside_diff, 3.5, f"Pixels outside ROI were altered too much: {mean_outside_diff:.3f}")

    def test_05_cli_no_audio_preview_frame_and_analyze_only(self) -> None:
        # --no-audio
        no_audio_out = self.tmpdir / "cli_no_audio.mp4"
        self._run_cli([
            str(self.still_alpha_mp4),
            "-o", str(no_audio_out),
            "--mode", "still",
            "--no-audio",
        ])
        probe = ffprobe_json(no_audio_out)
        audio_streams = [s for s in probe["streams"] if s.get("codec_type") == "audio"]
        self.assertEqual(len(audio_streams), 0, "--no-audio output should not contain an audio stream")

        # --preview-frame + --preview-out
        preview_png = self.tmpdir / "preview_frame_10.png"
        self._run_cli([
            str(self.still_alpha_mp4),
            "--preview-frame", "10",
            "--preview-out", str(preview_png),
        ])
        self.assertTrue(preview_png.exists(), "Preview PNG was not created")
        img = cv2.imread(str(preview_png))
        self.assertIsNotNone(img, "Preview PNG could not be decoded")
        self.assertGreaterEqual(img.shape[0], self.h)
        self.assertGreaterEqual(img.shape[1], self.w)

        # --analyze-only
        analyze_out = self.tmpdir / "should_not_exist.mp4"
        res = self._run_cli([
            str(self.still_alpha_mp4),
            "-o", str(analyze_out),
            "--analyze-only",
        ])
        self.assertFalse(analyze_out.exists(), "--analyze-only must not write an output video")
        self.assertTrue(len(res.stdout.strip()) > 0, "--analyze-only should print analysis summary")

    # ------------------------------------------------------------------
    # 4. Edge cases: no-audio input, cancel_event, invalid paths, preview cache
    # ------------------------------------------------------------------
    def test_06_edge_cases_no_audio_cancel_invalid_and_cache(self) -> None:
        from overlay_remover import RemovalConfig, preview_frame, probe_video, process_video

        # A. Input video with NO audio stream (preserve_audio=True should handle gracefully)
        out_no_audio = self.tmpdir / "from_silent_input.mp4"
        cfg = RemovalConfig(mode="still", preserve_audio=True)
        stats = process_video(str(self.still_no_audio_mp4), str(out_no_audio), cfg)
        self.assertTrue(out_no_audio.exists())
        self.assertFalse(stats.get("audio_preserved", True))
        self.assertFalse(probe_video(str(out_no_audio))["has_audio"])

        # B. Cancel event triggered mid-processing
        cancel_out = self.tmpdir / "cancelled_out.mp4"
        cancel_ev = threading.Event()
        progress_calls: list[tuple[int, int, str]] = []

        def on_progress(done: int, total: int, msg: str) -> None:
            progress_calls.append((done, total, msg))
            if done >= 3:
                cancel_ev.set()

        cancel_stats = process_video(
            str(self.video_alpha_mp4),
            str(cancel_out),
            RemovalConfig(mode="video", temporal_window=9),
            progress_cb=on_progress,
            cancel_event=cancel_ev,
        )
        self.assertTrue(cancel_stats.get("cancelled", False), f"Expected cancelled=True, got {cancel_stats}")
        self.assertTrue(len(progress_calls) >= 1, "progress_cb was never invoked")

        # C. Preview frame with reusable cache dict
        cache: dict = {}
        orig1, clean1, info1 = preview_frame(str(self.still_alpha_mp4), 5, RemovalConfig(mode="still"), cache=cache)
        orig2, clean2, info2 = preview_frame(str(self.still_alpha_mp4), 20, RemovalConfig(mode="still"), cache=cache)
        self.assertEqual(orig1.shape, (self.h, self.w, 3))
        self.assertEqual(clean1.shape, (self.h, self.w, 3))
        self.assertEqual(orig2.shape, (self.h, self.w, 3))
        self.assertEqual(clean2.shape, (self.h, self.w, 3))
        self.assertIsInstance(info1, dict)
        self.assertIsInstance(info2, dict)
        self.assertGreater(len(cache), 0, "preview_frame should populate shared cache for fast scrubbing")

        # D. Invalid input path (API & CLI)
        missing_path = str(self.tmpdir / "does_not_exist_12345.mp4")
        with self.assertRaises((FileNotFoundError, ValueError, RuntimeError, OSError)):
            process_video(missing_path, str(self.tmpdir / "bad_out.mp4"), RemovalConfig())

        bad_cli = self._run_cli([missing_path, "-o", str(self.tmpdir / "bad_cli.mp4")], expect_ok=False)
        self.assertNotEqual(bad_cli.returncode, 0, "CLI should exit non-zero on missing input file")

    # ------------------------------------------------------------------
    # 5. GUI instantiation / smoke check
    # ------------------------------------------------------------------
    def test_07_gui_import_and_preview_smoke(self) -> None:
        import importlib

        gui_mod = importlib.import_module("overlay_remover.gui")
        self.assertIsNotNone(gui_mod)

        if sys.platform != "win32" and not os.environ.get("DISPLAY"):
            self.skipTest("Skipping GUI screenshot capture on headless non-Windows environment (DISPLAY unset)")

        if sys.platform != "win32":
            try:
                from PIL import ImageGrab  # noqa: F401
            except ImportError:
                self.skipTest("Skipping GUI screenshot capture on non-Windows without Pillow ImageGrab")

        # Smoke-test launching the GUI with a synthetic video and --screenshot-out
        gui_shot = self.tmpdir / "gui_smoke.png"
        cmd = [
            sys.executable,
            "-m", "overlay_remover.gui",
            str(self.still_alpha_mp4),
            "--screenshot-out", str(gui_shot),
        ]
        res = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
            creationflags=CREATION_FLAGS,
        )
        self.assertEqual(
            res.returncode,
            0,
            f"GUI smoke launch failed (rc={res.returncode})\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertTrue(gui_shot.exists(), "GUI --screenshot-out did not save a screenshot")
        img = cv2.imread(str(gui_shot))
        self.assertIsNotNone(img, "GUI screenshot is not a readable image")
        self.assertGreater(img.shape[0], 200, "GUI screenshot height unexpectedly small")
        self.assertGreater(img.shape[1], 300, "GUI screenshot width unexpectedly small")

    # ------------------------------------------------------------------
    # 6. Regression tests: overwrite guard, ROI validation, rotation & PCM audio
    # ------------------------------------------------------------------
    def test_08_cli_refuses_overwrite_input(self) -> None:
        res = self._run_cli(
            [str(self.still_alpha_mp4), "-o", str(self.still_alpha_mp4)],
            expect_ok=False,
        )
        self.assertEqual(res.returncode, 2, f"Expected exit code 2, got {res.returncode}")
        self.assertIn("output path must be different", (res.stderr or "").lower())

    def test_09_out_of_bounds_and_tiny_roi_rejected(self) -> None:
        from overlay_remover import RemovalConfig, preview_frame, process_video

        for bad_roi in ((5000, 0, 100, 100), (0, 0, 4, 4)):
            cfg = RemovalConfig(mode="still", roi=bad_roi)
            with self.subTest(roi=bad_roi):
                with self.assertRaises(ValueError):
                    preview_frame(str(self.still_alpha_mp4), 10, cfg)
                with self.assertRaises(ValueError):
                    process_video(
                        str(self.still_alpha_mp4),
                        str(self.tmpdir / f"bad_roi_{bad_roi[0]}.mp4"),
                        cfg,
                    )

    def test_10_rotated_video_and_pcm_audio_fallback(self) -> None:
        from overlay_remover import RemovalConfig, process_video
        from overlay_remover.video_io import read_frame

        # A. Rotated portrait MP4 (stored 256x160 with 90-deg rotation metadata -> decoded 160x256)
        rotated_mp4 = self.tmpdir / "rotated_portrait.mp4"
        rot_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(self.still_alpha_mp4),
            "-c", "copy",
            "-metadata:s:v:0", "rotate=90",
            str(rotated_mp4),
        ]
        subprocess.run(rot_cmd, check=True, capture_output=True, creationflags=CREATION_FLAGS)

        expected_first = read_frame(str(rotated_mp4), 0)
        rot_out = self.tmpdir / "rotated_cleaned.mp4"
        stats = process_video(str(rotated_mp4), str(rot_out), RemovalConfig(mode="still"))
        self.assertFalse(stats["cancelled"])
        self.assertTrue(rot_out.is_file())
        cleaned_first = read_frame(str(rot_out), 0)
        self.assertEqual(
            cleaned_first.shape[:2],
            expected_first.shape[:2],
            "Output dimensions should match decoded rotated frame dimensions",
        )

        # B. MOV input with PCM audio (incompatible with MP4 -c:a copy) -> should transcode to AAC
        pcm_mov = self.tmpdir / "pcm_audio.mov"
        pcm_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(self.still_alpha_mp4),
            "-c:v", "copy",
            "-c:a", "pcm_s16le",
            str(pcm_mov),
        ]
        subprocess.run(pcm_cmd, check=True, capture_output=True, creationflags=CREATION_FLAGS)

        pcm_out = self.tmpdir / "pcm_cleaned.mp4"
        pcm_stats = process_video(
            str(pcm_mov), str(pcm_out), RemovalConfig(mode="still", preserve_audio=True)
        )
        self.assertTrue(pcm_stats["audio_preserved"])
        probe_out = ffprobe_json(pcm_out)
        audio_streams = [s for s in probe_out.get("streams", []) if s.get("codec_type") == "audio"]
        self.assertEqual(len(audio_streams), 1)
        self.assertEqual(audio_streams[0].get("codec_name"), "aac")


if __name__ == "__main__":
    unittest.main(verbosity=2)
