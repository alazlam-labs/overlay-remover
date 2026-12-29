from __future__ import annotations

from dataclasses import dataclass

VALID_MODES = ("auto", "still", "video")
VALID_BLEND_MODES = ("auto", "alpha", "screen", "additive")
VALID_DEVICES = ("auto", "cpu", "gpu")


@dataclass
class RemovalConfig:
    """Configuration for offline overlay removal."""

    mode: str = "auto"
    blend_mode: str = "auto"
    opacity: float | None = None
    strength: float = 1.0
    roi: tuple[int, int, int, int] | None = None
    temporal_window: int = 15
    preserve_audio: bool = True
    device: str = "auto"

    def __post_init__(self) -> None:
        self.mode = str(self.mode).strip().lower()
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected one of {VALID_MODES}")

        self.blend_mode = str(self.blend_mode).strip().lower()
        if self.blend_mode not in VALID_BLEND_MODES:
            raise ValueError(
                f"Invalid blend_mode {self.blend_mode!r}; expected one of {VALID_BLEND_MODES}"
            )

        if self.opacity is not None:
            self.opacity = float(self.opacity)
            if not (0.01 <= self.opacity <= 0.95):
                raise ValueError(
                    f"opacity must be between 0.01 and 0.95 (recommended 0.05..0.90), got {self.opacity}"
                )

        self.strength = float(self.strength)
        if not (0.0 <= self.strength <= 2.0):
            raise ValueError(
                f"strength must be between 0.0 and 2.0 (recommended 0.0..1.5), got {self.strength}"
            )

        if self.roi is not None:
            if len(self.roi) != 4:
                raise ValueError(f"roi must be a 4-tuple (x, y, w, h), got {self.roi!r}")
            x, y, w, h = (int(v) for v in self.roi)
            if w <= 0 or h <= 0:
                raise ValueError(f"roi width and height must be positive, got {(x, y, w, h)}")
            self.roi = (x, y, w, h)

        self.temporal_window = int(self.temporal_window)
        if self.temporal_window < 5:
            raise ValueError(f"temporal_window must be >= 5, got {self.temporal_window}")
        if self.temporal_window % 2 == 0:
            self.temporal_window += 1

        self.preserve_audio = bool(self.preserve_audio)

        self.device = str(self.device).strip().lower()
        if self.device not in VALID_DEVICES:
            raise ValueError(f"Invalid device {self.device!r}; expected one of {VALID_DEVICES}")
