from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .algorithms import detect_overlay_profile, preview_frame, process_video
from .config import RemovalConfig, VALID_BLEND_MODES, VALID_DEVICES, VALID_MODES
from .video_io import probe_video


def _parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be formatted as x,y,w,h (4 integers)")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI values must be integers: x,y,w,h") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("ROI width and height must be positive")
    return (x, y, w, h)


def _default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_cleaned.mp4")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="overlay_remover",
        description="Offline MP4 semi-transparent image and video overlay removal tool.",
    )
    parser.add_argument("input", help="Path to input MP4 video file.")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path to output MP4 file (default: <stem>_cleaned.mp4 beside input).",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="auto",
        help="Overlay type: auto, still, or video (default: auto).",
    )
    parser.add_argument(
        "--blend",
        choices=VALID_BLEND_MODES,
        default="auto",
        help="Blend model: auto, alpha, screen, or additive (default: auto).",
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=None,
        help="Manual overlay opacity in [0.05..0.90] (default: auto-estimate).",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Removal strength multiplier in [0.0..1.5] (default: 1.0).",
    )
    parser.add_argument(
        "--roi",
        type=_parse_roi,
        default=None,
        help="Optional region of interest as x,y,w,h (pixels outside ROI stay untouched).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=15,
        help="Odd temporal window size >= 5 for video overlay mode (default: 15).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not copy the source audio stream into the output video.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Probe video and auto-detect overlay profile without encoding a video.",
    )
    parser.add_argument(
        "--preview-frame",
        type=int,
        default=None,
        help="Render a single preview frame (0-based index) instead of processing the whole video.",
    )
    parser.add_argument(
        "--preview-out",
        default=None,
        help="Output PNG path for --preview-frame (default: <stem>_preview_f<N>.png).",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="With --preview-frame, save Before | After side-by-side image instead of cleaned frame only.",
    )
    parser.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default="auto",
        help="Compute device: auto, cpu, or gpu (default: auto).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print final report as JSON.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress messages.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 2

    try:
        config = RemovalConfig(
            mode=args.mode,
            blend_mode=args.blend,
            opacity=args.opacity,
            strength=args.strength,
            roi=args.roi,
            temporal_window=args.window,
            preserve_audio=not args.no_audio,
            device=args.device,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.analyze_only:
            meta = probe_video(str(input_path))
            profile = detect_overlay_profile(str(input_path))
            payload = {"video": meta, "profile": profile}
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(
                    f"Video: {meta['width']}x{meta['height']} @ {meta['fps']:.3f} fps, "
                    f"{meta['frame_count']} frames, {meta['duration']:.2f}s, "
                    f"audio={'yes (' + str(meta['audio_codec']) + ')' if meta['has_audio'] else 'no'}"
                )
                print(
                    f"Overlay: mode={profile['mode']}, blend={profile['blend_mode']}, "
                    f"opacity={profile['opacity']:.3f}, confidence={profile['confidence']:.2f}"
                )
                print(f"Summary: {profile['summary']}")
            return 0

        if args.preview_frame is not None:
            orig, cleaned, info = preview_frame(str(input_path), args.preview_frame, config)
            out_png = (
                Path(args.preview_out)
                if args.preview_out
                else input_path.with_name(f"{input_path.stem}_preview_f{args.preview_frame}.png")
            )
            out_png.parent.mkdir(parents=True, exist_ok=True)
            img_to_save = np.hstack([orig, cleaned]) if args.side_by_side else cleaned
            if not cv2.imwrite(str(out_png), img_to_save):
                raise RuntimeError(f"Failed to write preview image: {out_png}")
            result = {
                "preview_path": str(out_png),
                "frame_index": int(args.preview_frame),
                "side_by_side": bool(args.side_by_side),
                **info,
            }
            if args.as_json:
                print(json.dumps(result, indent=2))
            elif not args.quiet:
                print(f"Saved preview frame {args.preview_frame} -> {out_png}")
                print(
                    f"Mode={info.get('mode')}, Blend={info.get('blend_mode')}, "
                    f"Opacity={info.get('opacity', 0.0):.3f}"
                )
            return 0

        output_path = Path(args.output) if args.output else _default_output_path(input_path)
        if input_path.resolve() == output_path.resolve():
            print(
                "Error: output path must be different from input path (cannot overwrite input in place).",
                file=sys.stderr,
            )
            return 2

        last_bucket = -1

        def _progress(done: int, total: int, msg: str) -> None:
            nonlocal last_bucket
            if args.quiet or args.as_json:
                return
            if total <= 0:
                print(msg, flush=True)
                return
            pct = int((done * 100) / max(1, total))
            bucket = pct // 20
            if bucket > last_bucket or done == total:
                last_bucket = bucket
                print(f"[{pct:3d}%] {done}/{total} - {msg}", flush=True)

        stats = process_video(
            str(input_path),
            str(output_path),
            config,
            progress_cb=_progress,
        )

        if args.as_json:
            print(json.dumps(stats, indent=2))
        elif not args.quiet:
            print(
                f"Done: {stats['output_path']} "
                f"({stats['frames_processed']} frames in {stats['elapsed_sec']:.2f}s, "
                f"mode={stats['detected_mode']}, blend={stats['detected_blend']}, "
                f"opacity={stats['estimated_opacity']:.3f}, "
                f"audio_preserved={stats['audio_preserved']})"
            )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
