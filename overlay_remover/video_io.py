from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def _creation_flags() -> int:
    """Return subprocess flags that hide console windows on Windows."""
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _find_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe binary from env override or PATH without spawning consoles."""
    env_var = f"OVERLAY_REMOVER_{name.upper()}"
    env_path = os.environ.get(env_var, "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return str(candidate)
        found_env = shutil.which(env_path)
        if found_env:
            return found_env
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(
        f"Required executable {name!r} was not found on PATH (or set {env_var})."
    )


def _parse_rate(rate_str: str | None) -> tuple[float, str | None]:
    """Parse an ffprobe rational frame-rate string like '24/1' or '30000/1001'."""
    if not rate_str:
        return 0.0, None
    text = str(rate_str).strip()
    if "/" in text:
        parts = text.split("/", 1)
        try:
            num = float(parts[0])
            den = float(parts[1])
            if num > 0 and den > 0:
                return num / den, text
        except ValueError:
            return 0.0, None
    else:
        try:
            val = float(text)
            if val > 0:
                return val, text
        except ValueError:
            return 0.0, None
    return 0.0, None


def _run_ffprobe_json(path: str) -> dict:
    video_path = Path(path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not video_path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    ffprobe = _find_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path.resolve()),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        creationflags=_creation_flags(),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise ValueError(f"ffprobe failed for {path!r}: {err or 'unreadable file'}")

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"ffprobe returned invalid JSON for {path!r}") from exc


def probe_video_details(path: str) -> tuple[dict, str | None]:
    """Probe video metadata plus exact rational FPS string for FFmpeg encoding."""
    data = _run_ffprobe_json(path)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in {path!r}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)

    # Account for display rotation metadata (e.g. portrait phone videos) so probed
    # dimensions match OpenCV's auto-oriented decoded frames.
    rotation = 0
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            rotation = 0
    if rotation == 0:
        for side in video_stream.get("side_data_list") or []:
            if "rotation" in side:
                try:
                    rotation = int(round(float(side["rotation"])))
                    break
                except (TypeError, ValueError):
                    pass
    if abs(rotation) % 180 == 90 and width > 0 and height > 0:
        width, height = height, width

    fps, fps_rational = _parse_rate(video_stream.get("avg_frame_rate"))
    if fps <= 0.0:
        fps, fps_rational = _parse_rate(video_stream.get("r_frame_rate"))

    frame_count = 0
    raw_nb_frames = video_stream.get("nb_frames")
    if raw_nb_frames is not None:
        try:
            frame_count = int(raw_nb_frames)
        except (TypeError, ValueError):
            frame_count = 0

    duration = 0.0
    for raw_dur in (video_stream.get("duration"), fmt.get("duration")):
        if raw_dur is not None:
            try:
                val = float(raw_dur)
                if val > 0:
                    duration = val
                    break
            except (TypeError, ValueError):
                pass

    if width <= 0 or height <= 0 or fps <= 0.0 or frame_count <= 0:
        cap = cv2.VideoCapture(str(path))
        try:
            if cap.isOpened():
                if width <= 0:
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                if height <= 0:
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                if fps <= 0.0:
                    cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    if cap_fps > 0:
                        fps = cap_fps
                if frame_count <= 0:
                    cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if cap_frames > 0:
                        frame_count = cap_frames
        finally:
            cap.release()

    if frame_count <= 0 and duration > 0.0 and fps > 0.0:
        frame_count = max(1, int(round(duration * fps)))
    if duration <= 0.0 and frame_count > 0 and fps > 0.0:
        duration = float(frame_count) / float(fps)

    if width <= 0 or height <= 0:
        raise ValueError(f"Could not determine valid video dimensions for {path!r}")

    info = {
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "frame_count": int(frame_count),
        "duration": float(duration),
        "has_audio": audio_stream is not None,
        "video_codec": str(video_stream.get("codec_name") or ""),
        "audio_codec": str(audio_stream.get("codec_name")) if audio_stream is not None else None,
        "pix_fmt": str(video_stream.get("pix_fmt") or ""),
    }
    return info, fps_rational


def probe_video(path: str) -> dict:
    """Return video metadata dictionary matching the public API contract."""
    info, _ = probe_video_details(path)
    return info


def sample_frame_indices(total_frames: int, max_frames: int) -> list[int]:
    """Return sorted unique evenly spaced frame indices across [0, total_frames - 1]."""
    if total_frames <= 0:
        return []
    count = max(1, min(int(max_frames), int(total_frames)))
    if count == total_frames:
        return list(range(total_frames))
    raw = np.linspace(0, total_frames - 1, num=count)
    indices = sorted({int(round(float(x))) for x in raw})
    return indices


def read_frame(path: str, frame_index: int) -> np.ndarray:
    """Read a single BGR frame at `frame_index` accurately."""
    if frame_index < 0:
        raise ValueError(f"frame_index must be >= 0, got {frame_index}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target = min(int(frame_index), total - 1) if total > 0 else int(frame_index)

        if target > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame

            # Fallback to sequential scan if seek failed on this container/codec
            cap.release()
            cap = cv2.VideoCapture(str(path))
            last_frame: np.ndarray | None = None
            idx = 0
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                last_frame = frm
                if idx == target:
                    return frm
                idx += 1
            if last_frame is not None:
                return last_frame
            raise ValueError(f"Could not decode frame {frame_index} from {path!r}")

        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Video contains no decodable frames: {path!r}")
        return frame
    finally:
        cap.release()


def read_frames_by_indices(path: str, indices: list[int]) -> list[tuple[int, np.ndarray]]:
    """Read specified frame indices sequentially in one accurate decode pass."""
    if not indices:
        return []
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    wanted = sorted({max(0, int(i)) for i in indices})
    wanted_set = set(wanted)
    max_wanted = wanted[-1]

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {path}")

    results: list[tuple[int, np.ndarray]] = []
    try:
        idx = 0
        while idx <= max_wanted:
            if idx in wanted_set:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                results.append((idx, frame))
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()
    return results


def read_frame_window(path: str, center_index: int, window_size: int) -> tuple[list[np.ndarray], int]:
    """Read a contiguous temporal window of frames around `center_index`.

    Returns `(frames, center_offset)` where `frames[center_offset]` is the requested frame.
    """
    info = probe_video(path)
    total = max(1, info["frame_count"])
    center = max(0, min(int(center_index), total - 1))
    half = max(0, int(window_size) // 2)
    start = max(0, center - half)
    end = min(total - 1, center + half)

    indices = list(range(start, end + 1))
    pairs = read_frames_by_indices(path, indices)
    if not pairs:
        frm = read_frame(path, center)
        return [frm], 0

    frames = [frm for _, frm in pairs]
    idx_list = [i for i, _ in pairs]
    if center in idx_list:
        offset = idx_list.index(center)
    else:
        offset = min(range(len(idx_list)), key=lambda k: abs(idx_list[k] - center))
    return frames, offset


def iter_video_frames(path: str) -> Iterator[tuple[int, np.ndarray]]:
    """Stream all BGR frames sequentially from `path`."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {path}")
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


MP4_COPY_AUDIO_CODECS = frozenset(
    {"aac", "mp3", "ac3", "eac3", "alac", "opus", "mp2", "flac"}
)


class FFmpegVideoWriter:
    """Stream raw BGR24 frames into FFmpeg H.264 while preserving audio."""

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        source_path: str | None = None,
        preserve_audio: bool = True,
        has_audio: bool = False,
        audio_codec: str | None = None,
        fps_rational: str | None = None,
        crf: int = 16,
        preset: str = "medium",
    ) -> None:
        self.output_path = Path(output_path).resolve()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps > 0 else 24.0
        self.fps_arg = fps_rational if fps_rational else f"{self.fps:.6f}"
        self.source_path = str(Path(source_path).resolve()) if source_path else None
        self.copy_audio = bool(preserve_audio and has_audio and self.source_path)
        self.audio_codec = str(audio_codec).strip().lower() if audio_codec else None
        self.crf = int(crf)
        self.preset = str(preset)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.output_path.stem}_",
            suffix=".tmp.mp4",
            dir=str(self.output_path.parent),
        )
        os.close(fd)
        self._tmp_path = Path(tmp_name).resolve()
        self._proc: subprocess.Popen[bytes] | None = None
        self._closed = False
        self._start()

    def _start(self) -> None:
        ffmpeg = _find_binary("ffmpeg")
        pix_fmt = "yuv420p" if (self.width % 2 == 0 and self.height % 2 == 0) else "yuv444p"

        cmd: list[str] = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            self.fps_arg,
            "-i",
            "pipe:0",
        ]

        if self.copy_audio and self.source_path is not None:
            cmd.extend(["-i", self.source_path, "-map", "0:v:0", "-map", "1:a:0?"])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                self.preset,
                "-crf",
                str(self.crf),
                "-pix_fmt",
                pix_fmt,
                "-r",
                self.fps_arg,
                "-movflags",
                "+faststart",
            ]
        )

        if self.copy_audio:
            if self.audio_codec is None or self.audio_codec in MP4_COPY_AUDIO_CODECS:
                cmd.extend(["-c:a", "copy"])
            else:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.append("-an")

        cmd.append(str(self._tmp_path))

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_creation_flags(),
        )

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._closed or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Video writer is already closed.")
        if frame_bgr.shape[0] != self.height or frame_bgr.shape[1] != self.width:
            raise ValueError(
                f"Frame shape mismatch: expected ({self.height}, {self.width}, 3), got {frame_bgr.shape}"
            )
        if frame_bgr.dtype != np.uint8:
            frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
        frame_c = np.ascontiguousarray(frame_bgr)
        try:
            self._proc.stdin.write(frame_c.tobytes())
        except BrokenPipeError as exc:
            stderr_text = self._collect_stderr()
            raise RuntimeError(f"FFmpeg terminated early while writing frames: {stderr_text}") from exc

    def _collect_stderr(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            return self._proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def close(self, commit: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None

        stderr_text = ""
        returncode = -1
        if proc is not None:
            try:
                if proc.stdin is not None:
                    try:
                        proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                    proc.stdin = None
                if not commit:
                    proc.terminate()
                _, err_bytes = proc.communicate(timeout=120)
                stderr_text = (err_bytes or b"").decode("utf-8", errors="replace").strip()
                returncode = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                returncode = -1
                stderr_text = "FFmpeg timed out while finalizing output."

        if commit:
            if returncode != 0:
                self._remove_tmp()
                raise RuntimeError(
                    f"FFmpeg encoding failed (exit {returncode}): {stderr_text or 'unknown error'}"
                )
            if not self._tmp_path.is_file() or self._tmp_path.stat().st_size == 0:
                self._remove_tmp()
                raise RuntimeError("FFmpeg produced an empty output file.")
            os.replace(str(self._tmp_path), str(self.output_path))
        else:
            self._remove_tmp()

    def abort(self) -> None:
        self.close(commit=False)

    def _remove_tmp(self) -> None:
        try:
            if self._tmp_path.exists():
                self._tmp_path.unlink()
        except OSError:
            pass
