"""Desktop GUI for the offline MP4 Overlay Remover."""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    from PIL import Image, ImageGrab, ImageTk

    _HAS_PIL = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageGrab = None  # type: ignore[assignment]
    ImageTk = None  # type: ignore[assignment]
    _HAS_PIL = False

if __package__ in (None, ""):
    _pkg_parent = str(Path(__file__).resolve().parent.parent)
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)

from overlay_remover import (
    RemovalConfig,
    detect_overlay_profile,
    preview_frame,
    probe_video,
    process_video,
)


# Clean neutral dark palette
COLORS = {
    "bg": "#13161C",
    "surface": "#1B2029",
    "surface_alt": "#222834",
    "canvas": "#0D1015",
    "border": "#2E3646",
    "text": "#EDF1F7",
    "muted": "#9AA5B8",
    "dim": "#6B768A",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "accent_soft": "#1D3354",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "danger_hover": "#DC2626",
    "roi": "#38BDF8",
}

FONT_UI = "Segoe UI" if sys.platform == "win32" else "Helvetica"
FONT_MONO = "Consolas" if sys.platform == "win32" else "Courier"


def enable_windows_dpi_awareness() -> None:
    """Make Tk sharp on Windows high-DPI monitors."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def format_duration(seconds: float) -> str:
    """Format seconds as M:SS.s or HH:MM:SS."""
    if seconds is None or seconds < 0:
        return "0:00.0"
    total = float(seconds)
    mins = int(total // 60)
    secs = total - mins * 60
    if mins >= 60:
        hrs = mins // 60
        mins = mins % 60
        return f"{hrs}:{mins:02d}:{secs:04.1f}"
    return f"{mins}:{secs:04.1f}"


def suggest_output_path(input_path: str, preferred_dir: str | None = None) -> str:
    """Suggest <stem>_cleaned.mp4 in preferred_dir or beside input_path."""
    src = Path(input_path)
    out_dir = Path(preferred_dir) if preferred_dir else src.parent
    return str(out_dir / f"{src.stem}_cleaned.mp4")


def clamp_odd_window(value: int, min_val: int = 5, max_val: int = 31) -> int:
    """Clamp temporal window to an odd integer in [min_val, max_val]."""
    val = max(min_val, min(max_val, int(value)))
    if val % 2 == 0:
        val = val + 1 if val < max_val else val - 1
    return val


def bgr_to_photoimage(bgr: np.ndarray, target_w: int, target_h: int) -> tk.PhotoImage:
    """Convert a BGR uint8 numpy image to a Tk PhotoImage sized to (target_w, target_h)."""
    tw = max(1, int(target_w))
    th = max(1, int(target_h))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if _HAS_PIL and Image is not None and ImageTk is not None:
        pil_img = Image.fromarray(rgb)
        if pil_img.size != (tw, th):
            resample = getattr(Image, "Resampling", Image).LANCZOS
            pil_img = pil_img.resize((tw, th), resample)
        return ImageTk.PhotoImage(pil_img)
    # Pure Tk PPM fallback when Pillow is not installed
    if rgb.shape[1] != tw or rgb.shape[0] != th:
        interp = cv2.INTER_AREA if (tw < rgb.shape[1] or th < rgb.shape[0]) else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (tw, th), interpolation=interp)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    header = f"P6 {tw} {th} 255\n".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")


def rgb_to_photoimage(rgb: np.ndarray) -> tk.PhotoImage:
    """Convert an already-sized RGB uint8 array to a Tk PhotoImage."""
    h, w = rgb.shape[:2]
    if _HAS_PIL and Image is not None and ImageTk is not None:
        return ImageTk.PhotoImage(Image.fromarray(rgb))
    rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
    header = f"P6 {w} {h} 255\n".encode("ascii")
    return tk.PhotoImage(data=header + rgb_c.tobytes(), format="PPM")


def capture_window_screenshot(root: tk.Tk, out_path: str) -> bool:
    """Capture the Tk window cleanly to a PNG file on Windows (or generic fallback)."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    root.update_idletasks()
    root.update()

    if sys.platform == "win32":
        # Prefer PrintWindow(PW_RENDERFULLCONTENT) so occluded windows still capture cleanly.
        try:
            hwnd = int(root.winfo_id())
            # winfo_id on Tk root returns inner frame HWND; get top-level ancestor for full window.
            GA_ROOT = 2
            top_hwnd = ctypes.windll.user32.GetAncestor(hwnd, GA_ROOT)
            if top_hwnd:
                hwnd = top_hwnd

            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            rect = RECT()
            if ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w > 10 and h > 10:
                    user32 = ctypes.windll.user32
                    gdi32 = ctypes.windll.gdi32
                    hwnd_dc = user32.GetWindowDC(hwnd)
                    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
                    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
                    old_bmp = gdi32.SelectObject(mem_dc, bmp)
                    try:
                        PW_RENDERFULLCONTENT = 0x00000002
                        ok = user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
                        if not ok:
                            ok = user32.PrintWindow(hwnd, mem_dc, 0)
                        if ok:
                            class BITMAPINFOHEADER(ctypes.Structure):
                                _fields_ = [
                                    ("biSize", ctypes.c_uint32),
                                    ("biWidth", ctypes.c_int32),
                                    ("biHeight", ctypes.c_int32),
                                    ("biPlanes", ctypes.c_uint16),
                                    ("biBitCount", ctypes.c_uint16),
                                    ("biCompression", ctypes.c_uint32),
                                    ("biSizeImage", ctypes.c_uint32),
                                    ("biXPelsPerMeter", ctypes.c_int32),
                                    ("biYPelsPerMeter", ctypes.c_int32),
                                    ("biClrUsed", ctypes.c_uint32),
                                    ("biClrImportant", ctypes.c_uint32),
                                ]

                            bmi = BITMAPINFOHEADER()
                            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
                            bmi.biWidth = w
                            bmi.biHeight = -h  # top-down DIB
                            bmi.biPlanes = 1
                            bmi.biBitCount = 32
                            bmi.biCompression = 0  # BI_RGB

                            buf = (ctypes.c_ubyte * (w * h * 4))()
                            lines = gdi32.GetDIBits(
                                mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0
                            )
                            if lines > 0:
                                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
                                bgr = arr[:, :, :3]
                                if int(bgr.max()) > 0:
                                    cv2.imwrite(out_path, bgr)
                                    return True
                    finally:
                        gdi32.SelectObject(mem_dc, old_bmp)
                        gdi32.DeleteObject(bmp)
                        gdi32.DeleteDC(mem_dc)
                        user32.ReleaseDC(hwnd, hwnd_dc)
        except Exception:
            pass

    if _HAS_PIL and ImageGrab is not None:
        try:
            root.lift()
            root.attributes("-topmost", True)
            root.update()
            time.sleep(0.15)
            x = root.winfo_rootx()
            y = root.winfo_rooty()
            w = root.winfo_width()
            h = root.winfo_height()
            img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
            root.attributes("-topmost", False)
            img.save(out_path)
            return True
        except Exception:
            pass

    return False


class SegmentedControl(tk.Frame):
    """Flat, modern segmented option selector backed by a tk.StringVar."""

    def __init__(
        self,
        parent: tk.Widget,
        variable: tk.StringVar,
        options: list[tuple[str, str]],
        command: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent, bg=COLORS["border"], padx=1, pady=1)
        self.variable = variable
        self.command = command
        self._buttons: dict[str, tk.Button] = {}

        for idx, (label, value) in enumerate(options):
            self.columnconfigure(idx, weight=1, uniform="seg")
            btn = tk.Button(
                self,
                text=label,
                font=(FONT_UI, 9),
                relief="flat",
                bd=0,
                padx=8,
                pady=5,
                cursor="hand2",
                takefocus=False,
                command=lambda v=value: self._select(v),
            )
            btn.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 1, 0))
            self._buttons[value] = btn

        self.variable.trace_add("write", lambda *_: self._refresh())
        self._refresh()

    def _select(self, value: str) -> None:
        if self.variable.get() != value:
            self.variable.set(value)
        if self.command is not None:
            self.command()

    def _refresh(self) -> None:
        active = self.variable.get()
        for value, btn in self._buttons.items():
            if value == active:
                btn.configure(
                    bg=COLORS["accent"],
                    fg="#FFFFFF",
                    activebackground=COLORS["accent_hover"],
                    activeforeground="#FFFFFF",
                    font=(FONT_UI, 9, "bold"),
                )
            else:
                btn.configure(
                    bg=COLORS["surface_alt"],
                    fg=COLORS["muted"],
                    activebackground=COLORS["border"],
                    activeforeground=COLORS["text"],
                    font=(FONT_UI, 9),
                )


class OverlayRemoverApp:
    """Main Tkinter application for offline MP4 overlay removal."""

    def __init__(self, root: tk.Tk, initial_input: str | None = None) -> None:
        self.root = root
        self.root.title("Overlay Remover")
        self.root.configure(bg=COLORS["bg"])
        self.root.geometry("1260x850")
        self.root.minsize(980, 680)

        # State
        self.input_var = tk.StringVar(value="")
        self.output_var = tk.StringVar(value="")
        self.meta_var = tk.StringVar(value="No video loaded")

        self.mode_var = tk.StringVar(value="auto")
        self.blend_var = tk.StringVar(value="auto")
        self.auto_opacity_var = tk.BooleanVar(value=True)
        self.opacity_var = tk.DoubleVar(value=0.40)
        self.opacity_readout_var = tk.StringVar(value="Auto")
        self.strength_var = tk.DoubleVar(value=1.00)
        self.strength_readout_var = tk.StringVar(value="1.00")
        self.window_var = tk.IntVar(value=15)
        self.preserve_audio_var = tk.BooleanVar(value=True)

        self.view_mode_var = tk.StringVar(value="side")  # "side" | "split"
        self.frame_var = tk.IntVar(value=0)
        self.frame_info_var = tk.StringVar(value="Frame 0 / 0")
        self.preview_meta_var = tk.StringVar(value="Load an MP4 to preview")

        self.analysis_mode_var = tk.StringVar(value="-")
        self.analysis_blend_var = tk.StringVar(value="-")
        self.analysis_opacity_var = tk.StringVar(value="-")
        self.analysis_conf_var = tk.StringVar(value="-")
        self.analysis_summary_var = tk.StringVar(
            value="Click Auto-Analyze to inspect the loaded video."
        )
        self.roi_readout_var = tk.StringVar(value="Full frame")

        self.status_var = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0.0)

        # Runtime caches and synchronization
        self.video_meta: dict[str, Any] | None = None
        self.roi: tuple[int, int, int, int] | None = None
        self._custom_output_dir: str | None = None
        self._last_auto_output: str = ""
        self._preview_cache: dict[str, Any] = {}
        self._preview_cache_lock = threading.Lock()
        self._preview_req_id: int = 0
        self._preview_busy: bool = False
        self._analyze_busy: bool = False
        self._export_busy: bool = False
        self._cancel_event: threading.Event | None = None
        self._last_completed_output: str | None = None

        # Preview image buffers (BGR uint8) and canvas display geometry
        self._before_bgr: np.ndarray | None = None
        self._after_bgr: np.ndarray | None = None
        self._photo_refs: list[tk.PhotoImage] = []
        self._split_ratio: float = 0.5
        self._before_rect: tuple[int, int, int, int] | None = None  # (x0, y0, w, h)
        self._after_rect: tuple[int, int, int, int] | None = None
        self._drag_kind: str | None = None  # "roi" | "split"
        self._roi_drag_start: tuple[int, int] | None = None
        self._roi_drag_current: tuple[int, int] | None = None
        self._redraw_after_id: str | None = None

        self._setup_styles()
        self._build_layout()
        self._sync_control_states()

        if initial_input:
            self.load_video(initial_input, auto_preview=True)

    # ------------------------------------------------------------------
    # Styling & Layout
    # ------------------------------------------------------------------
    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background=COLORS["bg"], foreground=COLORS["text"])
        style.configure("App.TFrame", background=COLORS["bg"])
        style.configure("Card.TFrame", background=COLORS["surface"])
        style.configure("Alt.TFrame", background=COLORS["surface_alt"])

        style.configure(
            "Title.TLabel",
            background=COLORS["bg"],
            foreground=COLORS["text"],
            font=(FONT_UI, 14, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=COLORS["bg"],
            foreground=COLORS["muted"],
            font=(FONT_UI, 9),
        )
        style.configure(
            "Section.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["muted"],
            font=(FONT_UI, 8, "bold"),
        )
        style.configure(
            "Card.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=(FONT_UI, 9),
        )
        style.configure(
            "CardMuted.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["muted"],
            font=(FONT_UI, 9),
        )
        style.configure(
            "CardMono.TLabel",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            font=(FONT_MONO, 9),
        )
        style.configure(
            "Badge.TLabel",
            background=COLORS["surface_alt"],
            foreground=COLORS["text"],
            font=(FONT_MONO, 9),
            padding=(10, 5),
        )

        style.configure(
            "Dark.TEntry",
            fieldbackground=COLORS["surface_alt"],
            foreground=COLORS["text"],
            insertcolor=COLORS["text"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
            padding=(8, 6),
        )
        style.map(
            "Dark.TEntry",
            bordercolor=[("focus", COLORS["accent"])],
            lightcolor=[("focus", COLORS["accent"])],
        )

        style.configure(
            "Dark.TSpinbox",
            fieldbackground=COLORS["surface_alt"],
            foreground=COLORS["text"],
            background=COLORS["surface_alt"],
            arrowcolor=COLORS["text"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
            padding=(6, 4),
        )

        style.configure(
            "Dark.TCheckbutton",
            background=COLORS["surface"],
            foreground=COLORS["text"],
            indicatorcolor=COLORS["surface_alt"],
            indicatorbackground=COLORS["surface_alt"],
            font=(FONT_UI, 9),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", COLORS["surface"])],
            foreground=[("disabled", COLORS["dim"])],
            indicatorcolor=[("selected", COLORS["accent"])],
        )

        style.configure(
            "Dark.Horizontal.TScale",
            background=COLORS["surface"],
            troughcolor=COLORS["surface_alt"],
            bordercolor=COLORS["border"],
            sliderlength=16,
            sliderrelief="flat",
        )
        style.configure(
            "Scrubber.Horizontal.TScale",
            background=COLORS["bg"],
            troughcolor=COLORS["surface_alt"],
            bordercolor=COLORS["border"],
            sliderlength=18,
            sliderrelief="flat",
        )

        style.configure(
            "Accent.Horizontal.TProgressbar",
            troughcolor=COLORS["surface_alt"],
            background=COLORS["accent"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"],
            thickness=8,
        )

    def _make_button(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[[], None],
        kind: str = "secondary",
        padx: int = 12,
        pady: int = 6,
    ) -> tk.Button:
        if kind == "primary":
            bg, fg, active = COLORS["accent"], "#FFFFFF", COLORS["accent_hover"]
            font = (FONT_UI, 9, "bold")
        elif kind == "danger":
            bg, fg, active = COLORS["danger"], "#FFFFFF", COLORS["danger_hover"]
            font = (FONT_UI, 9, "bold")
        elif kind == "soft":
            bg, fg, active = COLORS["accent_soft"], "#DCEBFF", COLORS["accent"]
            font = (FONT_UI, 9, "bold")
        else:
            bg, fg, active = COLORS["surface_alt"], COLORS["text"], COLORS["border"]
            font = (FONT_UI, 9)

        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active,
            activeforeground="#FFFFFF",
            disabledforeground=COLORS["dim"],
            font=font,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            padx=padx,
            pady=pady,
            cursor="hand2",
        )

    def _make_card(self, parent: tk.Widget) -> tk.Frame:
        outer = tk.Frame(parent, bg=COLORS["border"], padx=1, pady=1)
        inner = tk.Frame(outer, bg=COLORS["surface"], padx=14, pady=12)
        inner.pack(fill="both", expand=True)
        outer._inner = inner  # type: ignore[attr-defined]
        return outer

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        # ---- Top Header + File Picker Bar ----
        top = tk.Frame(self.root, bg=COLORS["bg"], padx=16, pady=12)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)

        title_row = tk.Frame(top, bg=COLORS["bg"])
        title_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        title_row.columnconfigure(0, weight=1)

        title_left = tk.Frame(title_row, bg=COLORS["bg"])
        title_left.grid(row=0, column=0, sticky="w")
        ttk.Label(title_left, text="Overlay Remover", style="Title.TLabel").pack(side="left")
        ttk.Label(
            title_left,
            text="  Offline still and video overlay cleanup",
            style="Subtitle.TLabel",
        ).pack(side="left", padx=(6, 0), pady=(3, 0))

        self.meta_badge = ttk.Label(
            title_row,
            textvariable=self.meta_var,
            style="Badge.TLabel",
        )
        self.meta_badge.grid(row=0, column=1, sticky="e")

        io_card = self._make_card(top)
        io_card.grid(row=1, column=0, sticky="ew")
        io_inner = io_card._inner  # type: ignore[attr-defined]
        io_inner.columnconfigure(1, weight=1)

        # Row 0: Input MP4
        ttk.Label(io_inner, text="Input MP4", style="CardMuted.TLabel", width=11).grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        self.input_entry = ttk.Entry(io_inner, textvariable=self.input_var, style="Dark.TEntry")
        self.input_entry.grid(row=0, column=1, sticky="ew", padx=(4, 8), pady=(0, 8))
        self.input_entry.bind("<Return>", lambda _e: self._on_input_entry_commit())

        self.browse_in_btn = self._make_button(io_inner, "Browse...", self._browse_input)
        self.browse_in_btn.grid(row=0, column=2, padx=(0, 8), pady=(0, 8))

        self.analyze_btn = self._make_button(
            io_inner, "Auto-Analyze", self._on_analyze_clicked, kind="soft"
        )
        self.analyze_btn.grid(row=0, column=3, pady=(0, 8))

        # Row 1: Output MP4
        ttk.Label(io_inner, text="Output MP4", style="CardMuted.TLabel", width=11).grid(
            row=1, column=0, sticky="w"
        )
        self.output_entry = ttk.Entry(io_inner, textvariable=self.output_var, style="Dark.TEntry")
        self.output_entry.grid(row=1, column=1, sticky="ew", padx=(4, 8))

        self.browse_out_btn = self._make_button(io_inner, "Save As...", self._browse_output)
        self.browse_out_btn.grid(row=1, column=2, columnspan=2, sticky="ew")

        # ---- Main 2-Column Workspace ----
        body = tk.Frame(self.root, bg=COLORS["bg"], padx=16, pady=0)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=0, minsize=340)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # Left sidebar (fixed width, scrollable if viewport is short)
        sidebar_wrap = tk.Frame(body, bg=COLORS["bg"], width=340)
        sidebar_wrap.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        sidebar_wrap.grid_propagate(False)
        sidebar_wrap.rowconfigure(0, weight=1)
        sidebar_wrap.columnconfigure(0, weight=1)

        self._sidebar_canvas = tk.Canvas(
            sidebar_wrap,
            bg=COLORS["bg"],
            highlightthickness=0,
            bd=0,
        )
        self._sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        sidebar_inner = tk.Frame(self._sidebar_canvas, bg=COLORS["bg"])
        self._sidebar_win_id = self._sidebar_canvas.create_window(
            (0, 0), window=sidebar_inner, anchor="nw"
        )
        sidebar_inner.columnconfigure(0, weight=1)

        def _sync_sidebar_scroll(_event: Any = None) -> None:
            self._sidebar_canvas.configure(scrollregion=self._sidebar_canvas.bbox("all"))
            self._sidebar_canvas.itemconfigure(
                self._sidebar_win_id, width=self._sidebar_canvas.winfo_width()
            )

        sidebar_inner.bind("<Configure>", _sync_sidebar_scroll)
        self._sidebar_canvas.bind("<Configure>", _sync_sidebar_scroll)
        self._sidebar_canvas.bind(
            "<MouseWheel>",
            lambda e: self._sidebar_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
            if self._sidebar_canvas.bbox("all")
            and self._sidebar_canvas.bbox("all")[3] > self._sidebar_canvas.winfo_height()
            else None,
        )

        # -- Analysis Card --
        analysis_card = self._make_card(sidebar_inner)
        analysis_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        an = analysis_card._inner  # type: ignore[attr-defined]
        an.columnconfigure(1, weight=1)

        ttk.Label(an, text="OVERLAY ANALYSIS", style="Section.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )

        grid_meta = tk.Frame(an, bg=COLORS["surface"])
        grid_meta.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        grid_meta.columnconfigure(1, weight=1)
        grid_meta.columnconfigure(3, weight=1)

        ttk.Label(grid_meta, text="Type:", style="CardMuted.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=2
        )
        ttk.Label(grid_meta, textvariable=self.analysis_mode_var, style="CardMono.TLabel").grid(
            row=0, column=1, sticky="w", padx=(0, 10), pady=2
        )
        ttk.Label(grid_meta, text="Blend:", style="CardMuted.TLabel").grid(
            row=0, column=2, sticky="w", padx=(0, 6), pady=2
        )
        ttk.Label(grid_meta, textvariable=self.analysis_blend_var, style="CardMono.TLabel").grid(
            row=0, column=3, sticky="w", pady=2
        )

        ttk.Label(grid_meta, text="Opacity:", style="CardMuted.TLabel").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=2
        )
        ttk.Label(grid_meta, textvariable=self.analysis_opacity_var, style="CardMono.TLabel").grid(
            row=1, column=1, sticky="w", padx=(0, 10), pady=2
        )
        ttk.Label(grid_meta, text="Conf:", style="CardMuted.TLabel").grid(
            row=1, column=2, sticky="w", padx=(0, 6), pady=2
        )
        ttk.Label(grid_meta, textvariable=self.analysis_conf_var, style="CardMono.TLabel").grid(
            row=1, column=3, sticky="w", pady=2
        )

        self.analysis_summary_lbl = tk.Label(
            an,
            textvariable=self.analysis_summary_var,
            bg=COLORS["surface_alt"],
            fg=COLORS["muted"],
            font=(FONT_UI, 8),
            justify="left",
            anchor="w",
            wraplength=290,
            padx=8,
            pady=6,
        )
        self.analysis_summary_lbl.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        # -- Controls Card --
        ctrl_card = self._make_card(sidebar_inner)
        ctrl_card.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ct = ctrl_card._inner  # type: ignore[attr-defined]
        ct.columnconfigure(0, weight=1)

        ttk.Label(ct, text="REMOVAL SETTINGS", style="Section.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )

        # Mode selector
        ttk.Label(ct, text="Overlay Type", style="CardMuted.TLabel").grid(
            row=1, column=0, sticky="w", pady=(0, 4)
        )
        self.mode_seg = SegmentedControl(
            ct,
            self.mode_var,
            [("Auto", "auto"), ("Still Image", "still"), ("Video Overlay", "video")],
            command=self._on_setting_changed,
        )
        self.mode_seg.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        # Blend mode selector
        ttk.Label(ct, text="Blend Mode", style="CardMuted.TLabel").grid(
            row=3, column=0, sticky="w", pady=(0, 4)
        )
        self.blend_seg = SegmentedControl(
            ct,
            self.blend_var,
            [("Auto", "auto"), ("Alpha", "alpha"), ("Screen", "screen"), ("Additive", "additive")],
            command=self._on_setting_changed,
        )
        self.blend_seg.grid(row=4, column=0, sticky="ew", pady=(0, 10))

        # Opacity (Auto toggle + slider 0.05..0.85)
        op_hdr = tk.Frame(ct, bg=COLORS["surface"])
        op_hdr.grid(row=5, column=0, sticky="ew", pady=(0, 4))
        op_hdr.columnconfigure(0, weight=1)
        self.auto_opacity_chk = tk.Checkbutton(
            op_hdr,
            text="Auto Opacity",
            variable=self.auto_opacity_var,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            selectcolor=COLORS["accent"],
            activebackground=COLORS["surface"],
            activeforeground=COLORS["text"],
            font=(FONT_UI, 9),
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            command=self._on_opacity_toggle,
        )
        self.auto_opacity_chk.grid(row=0, column=0, sticky="w")
        ttk.Label(op_hdr, textvariable=self.opacity_readout_var, style="CardMono.TLabel").grid(
            row=0, column=1, sticky="e"
        )

        self.opacity_scale = ttk.Scale(
            ct,
            from_=0.05,
            to=0.85,
            variable=self.opacity_var,
            orient="horizontal",
            style="Dark.Horizontal.TScale",
            command=self._on_opacity_slide,
        )
        self.opacity_scale.grid(row=6, column=0, sticky="ew", pady=(0, 10))
        self.opacity_scale.bind("<ButtonRelease-1>", lambda _e: self._on_setting_changed())

        # Strength slider (0.2..1.5)
        st_hdr = tk.Frame(ct, bg=COLORS["surface"])
        st_hdr.grid(row=7, column=0, sticky="ew", pady=(0, 4))
        st_hdr.columnconfigure(0, weight=1)
        ttk.Label(st_hdr, text="Strength", style="CardMuted.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(st_hdr, textvariable=self.strength_readout_var, style="CardMono.TLabel").grid(
            row=0, column=1, sticky="e"
        )

        self.strength_scale = ttk.Scale(
            ct,
            from_=0.20,
            to=1.50,
            variable=self.strength_var,
            orient="horizontal",
            style="Dark.Horizontal.TScale",
            command=self._on_strength_slide,
        )
        self.strength_scale.grid(row=8, column=0, sticky="ew", pady=(0, 10))
        self.strength_scale.bind("<ButtonRelease-1>", lambda _e: self._on_setting_changed())

        # Temporal window (5..31 odd, for video mode)
        win_row = tk.Frame(ct, bg=COLORS["surface"])
        win_row.grid(row=9, column=0, sticky="ew", pady=(0, 10))
        win_row.columnconfigure(0, weight=1)
        ttk.Label(
            win_row,
            text="Temporal Window (video)",
            style="CardMuted.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.window_spin = ttk.Spinbox(
            win_row,
            from_=5,
            to=31,
            increment=2,
            textvariable=self.window_var,
            width=6,
            style="Dark.TSpinbox",
            command=self._on_window_changed,
        )
        self.window_spin.grid(row=0, column=1, sticky="e")
        self.window_spin.bind("<FocusOut>", lambda _e: self._on_window_changed())
        self.window_spin.bind("<Return>", lambda _e: self._on_window_changed())

        # Region (ROI)
        roi_hdr = tk.Frame(ct, bg=COLORS["surface"])
        roi_hdr.grid(row=10, column=0, sticky="ew", pady=(0, 4))
        roi_hdr.columnconfigure(0, weight=1)
        ttk.Label(roi_hdr, text="Region (ROI)", style="CardMuted.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.clear_roi_btn = self._make_button(
            roi_hdr, "Clear Region", self.clear_roi, padx=8, pady=2
        )
        self.clear_roi_btn.grid(row=0, column=1, sticky="e")

        ttk.Label(ct, textvariable=self.roi_readout_var, style="CardMono.TLabel").grid(
            row=11, column=0, sticky="w", pady=(0, 2)
        )
        tk.Label(
            ct,
            text="Drag a box on the Before preview to restrict cleanup.",
            bg=COLORS["surface"],
            fg=COLORS["dim"],
            font=(FONT_UI, 8),
            anchor="w",
        ).grid(row=12, column=0, sticky="w", pady=(0, 8))

        # Preserve Audio checkbox
        self.audio_chk = tk.Checkbutton(
            ct,
            text="Preserve original audio stream",
            variable=self.preserve_audio_var,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            selectcolor=COLORS["accent"],
            activebackground=COLORS["surface"],
            activeforeground=COLORS["text"],
            font=(FONT_UI, 9),
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.audio_chk.grid(row=13, column=0, sticky="w")

        # ---- Right Preview Panel ----
        preview_panel = tk.Frame(body, bg=COLORS["bg"])
        preview_panel.grid(row=0, column=1, sticky="nsew")
        preview_panel.columnconfigure(0, weight=1)
        preview_panel.rowconfigure(1, weight=1)

        # Preview toolbar
        ptool = tk.Frame(preview_panel, bg=COLORS["bg"])
        ptool.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ptool.columnconfigure(1, weight=1)

        self.view_seg = SegmentedControl(
            ptool,
            self.view_mode_var,
            [("Side-by-Side", "side"), ("Split Slider", "split")],
            command=self._redraw_canvas,
        )
        self.view_seg.grid(row=0, column=0, sticky="w")

        ttk.Label(ptool, textvariable=self.preview_meta_var, style="Subtitle.TLabel").grid(
            row=0, column=1, sticky="e"
        )

        # Preview canvas container
        canvas_border = tk.Frame(preview_panel, bg=COLORS["border"], padx=1, pady=1)
        canvas_border.grid(row=1, column=0, sticky="nsew")
        canvas_border.rowconfigure(0, weight=1)
        canvas_border.columnconfigure(0, weight=1)

        self.preview_canvas = tk.Canvas(
            canvas_border,
            bg=COLORS["canvas"],
            highlightthickness=0,
            bd=0,
        )
        self.preview_canvas.grid(row=0, column=0, sticky="nsew")
        self.preview_canvas.bind("<Configure>", self._on_canvas_resize)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.preview_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.preview_canvas.bind("<Motion>", self._on_canvas_motion)

        # Scrubber bar
        scrub = tk.Frame(preview_panel, bg=COLORS["bg"], pady=10)
        scrub.grid(row=2, column=0, sticky="ew")
        scrub.columnconfigure(1, weight=1)

        ttk.Label(scrub, textvariable=self.frame_info_var, style="Badge.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )

        self.frame_scale = ttk.Scale(
            scrub,
            from_=0,
            to=0,
            variable=self.frame_var,
            orient="horizontal",
            style="Scrubber.Horizontal.TScale",
            command=self._on_frame_slide,
        )
        self.frame_scale.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self.frame_scale.bind("<ButtonRelease-1>", lambda _e: self.request_preview())

        self.update_preview_btn = self._make_button(
            scrub, "Update Preview", self.request_preview, kind="soft"
        )
        self.update_preview_btn.grid(row=0, column=2, sticky="e")

        # ---- Bottom Export Footer Bar ----
        footer_border = tk.Frame(self.root, bg=COLORS["border"], height=1)
        footer_border.grid(row=2, column=0, sticky="ew")

        footer = tk.Frame(self.root, bg=COLORS["surface"], padx=16, pady=12)
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)

        status_col = tk.Frame(footer, bg=COLORS["surface"])
        status_col.grid(row=0, column=0, sticky="ew", padx=(0, 16))
        status_col.columnconfigure(0, weight=1)

        ttk.Label(status_col, textvariable=self.status_var, style="Card.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.progress_bar = ttk.Progressbar(
            status_col,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
            style="Accent.Horizontal.TProgressbar",
        )
        self.progress_bar.grid(row=1, column=0, sticky="ew")

        btn_col = tk.Frame(footer, bg=COLORS["surface"])
        btn_col.grid(row=0, column=1, sticky="e")

        self.open_folder_btn = self._make_button(
            btn_col, "Open Output Folder", self._open_output_folder
        )
        self.open_folder_btn.pack(side="left", padx=(0, 8))

        self.cancel_btn = self._make_button(
            btn_col, "Cancel", self._on_cancel_clicked, kind="danger"
        )
        self.cancel_btn.pack(side="left", padx=(0, 8))

        self.export_btn = self._make_button(
            btn_col, "Remove Overlay", self._on_export_clicked, kind="primary", padx=18, pady=7
        )
        self.export_btn.pack(side="left")

    # ------------------------------------------------------------------
    # Config & Control Helpers
    # ------------------------------------------------------------------
    def build_config(self) -> RemovalConfig:
        """Build a RemovalConfig matching the current GUI controls."""
        opacity: float | None = None
        if not self.auto_opacity_var.get():
            opacity = round(max(0.05, min(0.85, float(self.opacity_var.get()))), 2)

        strength = round(max(0.20, min(1.50, float(self.strength_var.get()))), 2)
        try:
            win_raw = int(self.window_var.get())
        except Exception:
            win_raw = 15
        window = clamp_odd_window(win_raw)

        return RemovalConfig(
            mode=self.mode_var.get(),
            blend_mode=self.blend_var.get(),
            opacity=opacity,
            strength=strength,
            roi=self.roi,
            temporal_window=window,
            preserve_audio=bool(self.preserve_audio_var.get()),
            device="auto",
        )

    def _sync_control_states(self) -> None:
        has_video = self.video_meta is not None
        busy = self._export_busy

        if self.auto_opacity_var.get():
            self.opacity_readout_var.set("Auto")
            self.opacity_scale.state(["disabled"])
        else:
            val = float(self.opacity_var.get())
            self.opacity_readout_var.set(f"{int(round(val * 100))}% ({val:.2f})")
            self.opacity_scale.state(["!disabled"])

        self.strength_readout_var.set(f"{float(self.strength_var.get()):.2f}")

        if self.mode_var.get() == "still":
            self.window_spin.configure(state="disabled")
        else:
            self.window_spin.configure(state="normal")

        self.clear_roi_btn.configure(state="normal" if self.roi is not None else "disabled")
        self.analyze_btn.configure(
            state="normal" if (has_video and not self._analyze_busy and not busy) else "disabled"
        )
        self.update_preview_btn.configure(
            state="normal" if (has_video and not busy) else "disabled"
        )
        self.export_btn.configure(state="normal" if (has_video and not busy) else "disabled")
        if busy:
            self.cancel_btn.configure(
                state="normal", bg=COLORS["danger"], fg="#FFFFFF"
            )
        else:
            self.cancel_btn.configure(
                state="disabled", bg=COLORS["surface_alt"], fg=COLORS["dim"]
            )

        out_path = self.output_var.get().strip()
        can_open = bool(
            (self._last_completed_output and Path(self._last_completed_output).exists())
            or (out_path and Path(out_path).exists())
        )
        self.open_folder_btn.configure(state="normal" if can_open else "disabled")

    def _on_opacity_toggle(self) -> None:
        self._sync_control_states()
        self._on_setting_changed()

    def _on_opacity_slide(self, value: str) -> None:
        val = float(value)
        if not self.auto_opacity_var.get():
            self.opacity_readout_var.set(f"{int(round(val * 100))}% ({val:.2f})")

    def _on_strength_slide(self, value: str) -> None:
        self.strength_readout_var.set(f"{float(value):.2f}")

    def _on_window_changed(self) -> None:
        try:
            val = clamp_odd_window(int(self.window_var.get()))
        except Exception:
            val = 15
        self.window_var.set(val)
        self._on_setting_changed()

    def _on_setting_changed(self) -> None:
        self._sync_control_states()
        if self.video_meta is not None and not self._export_busy:
            self.request_preview()

    def set_roi(self, roi: tuple[int, int, int, int] | None) -> None:
        """Set or clear the active region of interest in video pixel coordinates."""
        self.roi = roi
        if roi is None:
            self.roi_readout_var.set("Full frame")
        else:
            x, y, w, h = roi
            self.roi_readout_var.set(f"x={x}, y={y}, w={w}, h={h}")
        self._sync_control_states()
        self._redraw_canvas()
        if self.video_meta is not None and not self._export_busy:
            self.request_preview()

    def clear_roi(self) -> None:
        """Reset ROI back to full frame."""
        self.set_roi(None)

    # ------------------------------------------------------------------
    # File Picking & Video Loading
    # ------------------------------------------------------------------
    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Input MP4 Video",
            filetypes=[("MP4 Videos", "*.mp4"), ("Video Files", "*.mp4;*.mov;*.mkv;*.avi"), ("All Files", "*.*")],
        )
        if path:
            self.load_video(path, auto_preview=True)

    def _browse_output(self) -> None:
        current = self.output_var.get().strip()
        init_dir = str(Path(current).parent) if current else ""
        init_file = Path(current).name if current else "cleaned.mp4"
        path = filedialog.asksaveasfilename(
            title="Save Cleaned MP4 As",
            defaultextension=".mp4",
            initialdir=init_dir or None,
            initialfile=init_file,
            filetypes=[("MP4 Video", "*.mp4"), ("All Files", "*.*")],
        )
        if path:
            self.output_var.set(path)
            self._custom_output_dir = str(Path(path).parent)
            self._sync_control_states()

    def _on_input_entry_commit(self) -> None:
        path = self.input_var.get().strip()
        if path:
            self.load_video(path, auto_preview=True)

    def load_video(
        self,
        path: str,
        auto_preview: bool = True,
        frame_index: int | None = None,
    ) -> bool:
        """Probe and load an input video into the UI."""
        clean_path = str(Path(path).expanduser())
        if not Path(clean_path).is_file():
            self.status_var.set(f"File not found: {clean_path}")
            return False

        try:
            meta = probe_video(clean_path)
        except Exception as exc:
            self.status_var.set(f"Failed to read video: {exc}")
            messagebox.showerror("Video Error", f"Could not inspect video:\n{exc}")
            return False

        self.input_var.set(clean_path)
        self.video_meta = meta
        with self._preview_cache_lock:
            self._preview_cache.clear()
        self._before_bgr = None
        self._after_bgr = None
        self.roi = None
        self.roi_readout_var.set("Full frame")
        self._last_completed_output = None

        # Suggest output path beside input or in user's chosen output folder
        current_out = self.output_var.get().strip()
        if not current_out or current_out == self._last_auto_output:
            suggested = suggest_output_path(clean_path, self._custom_output_dir)
            self.output_var.set(suggested)
            self._last_auto_output = suggested

        # Metadata badge
        w = int(meta.get("width", 0))
        h = int(meta.get("height", 0))
        fps = float(meta.get("fps", 0.0))
        dur = float(meta.get("duration", 0.0))
        frames = int(meta.get("frame_count", 0))
        has_audio = bool(meta.get("has_audio", False))
        audio_codec = str(meta.get("audio_codec") or "Audio").upper() if has_audio else "No Audio"
        self.meta_var.set(f"{w}x{h}  |  {fps:.2f} fps  |  {format_duration(dur)}  |  {audio_codec}")

        # Configure frame scrubber
        max_idx = max(0, frames - 1)
        self.frame_scale.configure(from_=0, to=max_idx)
        target_frame = 0 if frame_index is None else max(0, min(max_idx, int(frame_index)))
        self.frame_var.set(target_frame)
        self._update_frame_label(target_frame)

        # Reset analysis panel
        self.analysis_mode_var.set("-")
        self.analysis_blend_var.set("-")
        self.analysis_opacity_var.set("-")
        self.analysis_conf_var.set("-")
        self.analysis_summary_var.set("Click Auto-Analyze to inspect this video.")

        self.status_var.set(f"Loaded {Path(clean_path).name} ({frames} frames)")
        self._sync_control_states()

        if auto_preview:
            self.request_preview()
        return True

    def _update_frame_label(self, idx: int) -> None:
        if not self.video_meta:
            self.frame_info_var.set("Frame 0 / 0")
            return
        total = max(1, int(self.video_meta.get("frame_count", 1)))
        fps = float(self.video_meta.get("fps", 0.0))
        sec = idx / fps if fps > 0 else 0.0
        self.frame_info_var.set(f"Frame {idx} / {total - 1}  ({format_duration(sec)})")

    def _on_frame_slide(self, value: str) -> None:
        idx = int(round(float(value)))
        self.frame_var.set(idx)
        self._update_frame_label(idx)

    # ------------------------------------------------------------------
    # Auto-Analyze (Background Thread)
    # ------------------------------------------------------------------
    def _on_analyze_clicked(self) -> None:
        self.run_analyze(sync=False)

    def run_analyze(self, sync: bool = False) -> dict[str, Any] | None:
        """Run detect_overlay_profile in a background thread (or synchronously for tests)."""
        input_path = self.input_var.get().strip()
        if not input_path or not Path(input_path).is_file():
            return None

        self._analyze_busy = True
        self.analysis_summary_var.set("Analyzing sampled frames...")
        self.status_var.set("Analyzing overlay profile...")
        self._sync_control_states()

        def _apply_result(profile: dict[str, Any] | None, err: Exception | None) -> None:
            self._analyze_busy = False
            if err is not None:
                self.analysis_summary_var.set(f"Analysis failed: {err}")
                self.status_var.set(f"Analysis failed: {err}")
            elif profile is not None:
                mode_map = {"still": "Still Image", "video": "Video Overlay"}
                mode_raw = str(profile.get("mode", "auto"))
                blend_raw = str(profile.get("blend_mode", "auto"))
                opacity_val = profile.get("opacity")
                conf_val = profile.get("confidence")
                summary = str(profile.get("summary", "Analysis complete."))

                self.analysis_mode_var.set(mode_map.get(mode_raw, mode_raw.title()))
                self.analysis_blend_var.set(blend_raw.title())
                self.analysis_opacity_var.set(
                    f"{int(round(float(opacity_val) * 100))}% ({float(opacity_val):.2f})"
                    if opacity_val is not None
                    else "-"
                )
                self.analysis_conf_var.set(
                    f"{int(round(float(conf_val) * 100))}%"
                    if conf_val is not None
                    else "-"
                )
                self.analysis_summary_var.set(summary)
                self.status_var.set("Overlay analysis complete")
            self._sync_control_states()

        if sync:
            try:
                profile = detect_overlay_profile(input_path)
                _apply_result(profile, None)
                return profile
            except Exception as exc:
                _apply_result(None, exc)
                return None

        def _worker() -> None:
            try:
                profile = detect_overlay_profile(input_path)
                self._post_ui(lambda: _apply_result(profile, None))
            except Exception as exc:
                self._post_ui(lambda e=exc: _apply_result(None, e))

        threading.Thread(target=_worker, daemon=True).start()
        return None

    # ------------------------------------------------------------------
    # Live Preview (Background Thread with Shared Cache)
    # ------------------------------------------------------------------
    def request_preview(self, sync: bool = False) -> bool:
        """Render the selected frame preview with current settings."""
        input_path = self.input_var.get().strip()
        if not input_path or not Path(input_path).is_file() or not self.video_meta:
            return False

        frame_idx = int(self.frame_var.get())
        config = self.build_config()
        self._preview_req_id += 1
        req_id = self._preview_req_id
        self._preview_busy = True
        self.preview_meta_var.set(f"Rendering preview for frame {frame_idx}...")

        def _apply_preview(
            orig: np.ndarray | None,
            cleaned: np.ndarray | None,
            info: dict[str, Any] | None,
            err: Exception | None,
        ) -> None:
            if req_id != self._preview_req_id:
                return
            self._preview_busy = False
            if err is not None:
                self.preview_meta_var.set(f"Preview error: {err}")
                self.status_var.set(f"Preview error: {err}")
                return
            if orig is not None and cleaned is not None:
                self._before_bgr = orig
                self._after_bgr = cleaned
                info_dict = info or {}
                m = info_dict.get("mode", config.mode)
                b = info_dict.get("blend_mode", config.blend_mode)
                op = info_dict.get("opacity", config.opacity)
                op_str = f"{int(round(float(op) * 100))}%" if op is not None else "auto"
                self.preview_meta_var.set(
                    f"Preview: mode={m}  |  blend={b}  |  opacity={op_str}  |  strength={config.strength:.2f}"
                )
                self._redraw_canvas()

        if sync:
            try:
                with self._preview_cache_lock:
                    orig, cleaned, info = preview_frame(
                        input_path, frame_idx, config, cache=self._preview_cache
                    )
                _apply_preview(orig, cleaned, info, None)
                return True
            except Exception as exc:
                _apply_preview(None, None, None, exc)
                return False

        def _worker() -> None:
            try:
                with self._preview_cache_lock:
                    orig, cleaned, info = preview_frame(
                        input_path, frame_idx, config, cache=self._preview_cache
                    )
                self._post_ui(lambda: _apply_preview(orig, cleaned, info, None))
            except Exception as exc:
                self._post_ui(lambda e=exc: _apply_preview(None, None, None, e))

        threading.Thread(target=_worker, daemon=True).start()
        return True

    # ------------------------------------------------------------------
    # Canvas Rendering & Interactive ROI / Split Drag
    # ------------------------------------------------------------------
    def _on_canvas_resize(self, _event: Any = None) -> None:
        if self._redraw_after_id is not None:
            try:
                self.root.after_cancel(self._redraw_after_id)
            except Exception:
                pass
        self._redraw_after_id = self.root.after(25, self._redraw_canvas)

    def _fit_size(self, src_w: int, src_h: int, max_w: int, max_h: int) -> tuple[int, int]:
        if src_w <= 0 or src_h <= 0 or max_w <= 1 or max_h <= 1:
            return (1, 1)
        scale = min(max_w / src_w, max_h / src_h)
        return (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale))))

    def _redraw_canvas(self) -> None:
        self._redraw_after_id = None
        c = self.preview_canvas
        c.delete("all")
        self._photo_refs.clear()
        self._before_rect = None
        self._after_rect = None

        cw = max(10, c.winfo_width())
        ch = max(10, c.winfo_height())

        if self._before_bgr is None or self._after_bgr is None:
            c.create_text(
                cw // 2,
                ch // 2,
                text="Open an MP4 video to inspect Before and After previews",
                fill=COLORS["dim"],
                font=(FONT_UI, 11),
            )
            return

        src_h, src_w = self._before_bgr.shape[:2]
        pad = 14
        view = self.view_mode_var.get()

        if view == "side":
            gap = 12
            avail_w = max(20, (cw - pad * 2 - gap) // 2)
            avail_h = max(20, ch - pad * 2 - 22)
            dw, dh = self._fit_size(src_w, src_h, avail_w, avail_h)

            total_w = dw * 2 + gap
            x_left = (cw - total_w) // 2
            x_right = x_left + dw + gap
            y_top = (ch - dh + 18) // 2

            self._before_rect = (x_left, y_top, dw, dh)
            self._after_rect = (x_right, y_top, dw, dh)

            img_before = bgr_to_photoimage(self._before_bgr, dw, dh)
            img_after = bgr_to_photoimage(self._after_bgr, dw, dh)
            self._photo_refs.extend([img_before, img_after])

            # Subtle labels above each image
            c.create_text(
                x_left,
                y_top - 12,
                text="BEFORE (drag to set ROI)",
                fill=COLORS["muted"],
                font=(FONT_UI, 8, "bold"),
                anchor="w",
            )
            c.create_text(
                x_right,
                y_top - 12,
                text="AFTER (cleaned)",
                fill=COLORS["success"],
                font=(FONT_UI, 8, "bold"),
                anchor="w",
            )

            c.create_image(x_left, y_top, image=img_before, anchor="nw")
            c.create_image(x_right, y_top, image=img_after, anchor="nw")

            c.create_rectangle(
                x_left - 1, y_top - 1, x_left + dw, y_top + dh, outline=COLORS["border"]
            )
            c.create_rectangle(
                x_right - 1, y_top - 1, x_right + dw, y_top + dh, outline=COLORS["border"]
            )

            self._draw_roi_overlay(c, self._before_rect, src_w, src_h, active=True)
            self._draw_roi_overlay(c, self._after_rect, src_w, src_h, active=False)
        else:
            avail_w = max(20, cw - pad * 2)
            avail_h = max(20, ch - pad * 2 - 22)
            dw, dh = self._fit_size(src_w, src_h, avail_w, avail_h)
            x0 = (cw - dw) // 2
            y0 = (ch - dh + 18) // 2
            self._before_rect = (x0, y0, dw, dh)

            before_rgb = cv2.cvtColor(
                cv2.resize(self._before_bgr, (dw, dh), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            after_rgb = cv2.cvtColor(
                cv2.resize(self._after_bgr, (dw, dh), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            split_px = max(1, min(dw - 1, int(round(dw * self._split_ratio))))
            composite = after_rgb.copy()
            composite[:, :split_px] = before_rgb[:, :split_px]

            photo = rgb_to_photoimage(composite)
            self._photo_refs.append(photo)

            c.create_text(
                x0,
                y0 - 12,
                text="BEFORE",
                fill=COLORS["muted"],
                font=(FONT_UI, 8, "bold"),
                anchor="w",
            )
            c.create_text(
                x0 + dw,
                y0 - 12,
                text="AFTER (drag center handle to compare)",
                fill=COLORS["success"],
                font=(FONT_UI, 8, "bold"),
                anchor="e",
            )

            c.create_image(x0, y0, image=photo, anchor="nw")
            c.create_rectangle(x0 - 1, y0 - 1, x0 + dw, y0 + dh, outline=COLORS["border"])

            # Draw active ROI if present
            self._draw_roi_overlay(c, self._before_rect, src_w, src_h, active=True)

            # Split line & grab handle
            sx = x0 + split_px
            c.create_line(sx, y0, sx, y0 + dh, fill="#FFFFFF", width=2)
            mid_y = y0 + dh // 2
            c.create_oval(
                sx - 12,
                mid_y - 12,
                sx + 12,
                mid_y + 12,
                fill=COLORS["accent"],
                outline="#FFFFFF",
                width=2,
            )
            c.create_text(sx, mid_y, text="<>", fill="#FFFFFF", font=(FONT_MONO, 8, "bold"))

    def _draw_roi_overlay(
        self,
        canvas: tk.Canvas,
        rect: tuple[int, int, int, int],
        src_w: int,
        src_h: int,
        active: bool,
    ) -> None:
        rx, ry, rw, rh = rect
        # Live drag preview rectangle takes priority on the active panel
        if active and self._drag_kind == "roi" and self._roi_drag_start and self._roi_drag_current:
            x1 = max(rx, min(rx + rw, self._roi_drag_start[0]))
            y1 = max(ry, min(ry + rh, self._roi_drag_start[1]))
            x2 = max(rx, min(rx + rw, self._roi_drag_current[0]))
            y2 = max(ry, min(ry + rh, self._roi_drag_current[1]))
            canvas.create_rectangle(
                x1, y1, x2, y2, outline=COLORS["roi"], width=2, dash=(4, 3)
            )
            return

        if self.roi is None:
            return
        ox, oy, ow, oh = self.roi
        x1 = rx + (ox / src_w) * rw
        y1 = ry + (oy / src_h) * rh
        x2 = rx + ((ox + ow) / src_w) * rw
        y2 = ry + ((oy + oh) / src_h) * rh
        if active:
            canvas.create_rectangle(x1, y1, x2, y2, outline=COLORS["roi"], width=2)
            canvas.create_rectangle(
                x1, max(ry, y1 - 16), min(rx + rw, x1 + 52), y1, fill=COLORS["roi"], outline=""
            )
            canvas.create_text(
                x1 + 4,
                max(ry + 2, y1 - 14),
                text="ROI",
                fill="#0A1018",
                font=(FONT_MONO, 8, "bold"),
                anchor="nw",
            )
        else:
            canvas.create_rectangle(
                x1, y1, x2, y2, outline=COLORS["roi"], width=1, dash=(4, 4)
            )

    def _point_in_rect(self, x: int, y: int, rect: tuple[int, int, int, int] | None) -> bool:
        if rect is None:
            return False
        rx, ry, rw, rh = rect
        return rx <= x <= rx + rw and ry <= y <= ry + rh

    def _near_split_line(self, x: int, y: int) -> bool:
        if self.view_mode_var.get() != "split" or self._before_rect is None:
            return False
        rx, ry, rw, rh = self._before_rect
        sx = rx + int(round(rw * self._split_ratio))
        return ry <= y <= ry + rh and abs(x - sx) <= 14

    def _on_canvas_motion(self, event: tk.Event) -> None:
        if self._near_split_line(event.x, event.y):
            self.preview_canvas.configure(cursor="sb_h_double_arrow")
        elif self._point_in_rect(event.x, event.y, self._before_rect):
            self.preview_canvas.configure(cursor="crosshair")
        else:
            self.preview_canvas.configure(cursor="")

    def _on_canvas_press(self, event: tk.Event) -> None:
        if self._before_rect is None:
            return
        if self._near_split_line(event.x, event.y):
            self._drag_kind = "split"
            return
        if self._point_in_rect(event.x, event.y, self._before_rect):
            self._drag_kind = "roi"
            self._roi_drag_start = (event.x, event.y)
            self._roi_drag_current = (event.x, event.y)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self._drag_kind == "split" and self._before_rect is not None:
            rx, _ry, rw, _rh = self._before_rect
            ratio = (event.x - rx) / max(1, rw)
            self._split_ratio = max(0.05, min(0.95, ratio))
            self._redraw_canvas()
        elif self._drag_kind == "roi":
            self._roi_drag_current = (event.x, event.y)
            self._redraw_canvas()

    def _on_canvas_release(self, event: tk.Event) -> None:
        if self._drag_kind == "roi" and self._before_rect and self._roi_drag_start and self._before_bgr is not None:
            rx, ry, rw, rh = self._before_rect
            src_h, src_w = self._before_bgr.shape[:2]
            x1 = max(rx, min(rx + rw, self._roi_drag_start[0]))
            y1 = max(ry, min(ry + rh, self._roi_drag_start[1]))
            x2 = max(rx, min(rx + rw, event.x))
            y2 = max(ry, min(ry + rh, event.y))

            vx1 = int(round((min(x1, x2) - rx) / max(1, rw) * src_w))
            vy1 = int(round((min(y1, y2) - ry) / max(1, rh) * src_h))
            vx2 = int(round((max(x1, x2) - rx) / max(1, rw) * src_w))
            vy2 = int(round((max(y1, y2) - ry) / max(1, rh) * src_h))

            vw = max(0, min(src_w, vx2) - max(0, vx1))
            vh = max(0, min(src_h, vy2) - max(0, vy1))
            self._drag_kind = None
            self._roi_drag_start = None
            self._roi_drag_current = None
            if vw >= 12 and vh >= 12:
                self.set_roi((max(0, vx1), max(0, vy1), vw, vh))
            else:
                self._redraw_canvas()
        else:
            self._drag_kind = None
            self._roi_drag_start = None
            self._roi_drag_current = None

    # ------------------------------------------------------------------
    # Export Pipeline (Background Thread with Progress & Cancel)
    # ------------------------------------------------------------------
    def _on_export_clicked(self) -> None:
        input_path = self.input_var.get().strip()
        output_path = self.output_var.get().strip()
        if not input_path or not Path(input_path).is_file():
            messagebox.showwarning("Missing Input", "Please select a valid input MP4 file.")
            return
        if not output_path:
            output_path = suggest_output_path(input_path, self._custom_output_dir)
            self.output_var.set(output_path)

        if Path(input_path).resolve() == Path(output_path).resolve():
            messagebox.showwarning(
                "Invalid Output Path",
                "Output path must be different from the input MP4 file.",
            )
            return

        config = self.build_config()
        self._cancel_event = threading.Event()
        self._export_busy = True
        self.progress_var.set(0.0)
        self.status_var.set("Starting overlay removal...")
        self._sync_control_states()

        def _progress_cb(current: int, total: int, message: str = "") -> None:
            pct = (100.0 * current / total) if total > 0 else 0.0
            label = message or f"Processing frame {current} / {total}"
            self._post_ui(lambda: self._update_progress(pct, label))

        def _worker() -> None:
            try:
                stats = process_video(
                    input_path,
                    output_path,
                    config,
                    progress_cb=_progress_cb,
                    cancel_event=self._cancel_event,
                )
                self._post_ui(lambda s=stats: self._on_export_done(s, None))
            except Exception as exc:
                self._post_ui(lambda e=exc: self._on_export_done(None, e))

        threading.Thread(target=_worker, daemon=True).start()

    def _update_progress(self, pct: float, message: str) -> None:
        self.progress_var.set(max(0.0, min(100.0, pct)))
        self.status_var.set(message)

    def _on_cancel_clicked(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.status_var.set("Cancelling...")
            self.cancel_btn.configure(state="disabled")

    def _on_export_done(self, stats: dict[str, Any] | None, err: Exception | None) -> None:
        self._export_busy = False
        self._cancel_event = None
        if err is not None:
            self.status_var.set(f"Export failed: {err}")
            messagebox.showerror("Export Failed", str(err))
        elif stats is not None:
            if stats.get("cancelled"):
                self.status_var.set("Export cancelled")
            else:
                self.progress_var.set(100.0)
                out = str(stats.get("output_path") or self.output_var.get().strip())
                self._last_completed_output = out
                elapsed = float(stats.get("elapsed_sec", 0.0))
                mode = stats.get("detected_mode", self.mode_var.get())
                blend = stats.get("detected_blend", self.blend_var.get())
                self.status_var.set(
                    f"Completed in {elapsed:.1f}s ({mode} / {blend}) -> {Path(out).name}"
                )
        self._sync_control_states()

    def _open_output_folder(self) -> None:
        target = self._last_completed_output or self.output_var.get().strip()
        if not target:
            return
        p = Path(target)
        try:
            if sys.platform == "win32":
                if p.exists():
                    subprocess.Popen(["explorer", "/select,", str(p)])
                elif p.parent.exists():
                    os.startfile(str(p.parent))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(p)] if p.exists() else ["open", str(p.parent)])
            else:
                subprocess.Popen(["xdg-open", str(p.parent)])
        except Exception as exc:
            self.status_var.set(f"Could not open folder: {exc}")

    # ------------------------------------------------------------------
    # Thread-safe UI dispatch
    # ------------------------------------------------------------------
    def _post_ui(self, fn: Callable[[], None]) -> None:
        try:
            if self.root.winfo_exists():
                self.root.after(0, fn)
        except Exception:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m overlay_remover.gui",
        description="Offline MP4 Overlay Remover desktop GUI",
    )
    parser.add_argument("input", nargs="?", help="Optional input MP4 file to open on launch")
    parser.add_argument(
        "--screenshot-out",
        dest="screenshot_out",
        default=None,
        help="Render the GUI (with preview and analysis if input is given), save a PNG screenshot, and exit",
    )
    parser.add_argument(
        "--preview-frame",
        dest="preview_frame",
        type=int,
        default=None,
        help="Optional frame index to show on startup or screenshot capture",
    )
    parser.add_argument(
        "--view",
        choices=("side", "split"),
        default="side",
        help="Initial preview layout: side (Side-by-Side) or split (Split Slider)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    enable_windows_dpi_awareness()
    root = tk.Tk()
    app = OverlayRemoverApp(root, initial_input=None)
    app.view_mode_var.set(args.view)

    if args.screenshot_out:
        if args.input and Path(args.input).is_file():
            # Pick a representative frame (~30% in) if --preview-frame was not specified
            meta_frame = args.preview_frame
            if meta_frame is None:
                try:
                    info = probe_video(args.input)
                    meta_frame = max(0, int(info.get("frame_count", 1) * 0.30))
                except Exception:
                    meta_frame = 0
            app.load_video(args.input, auto_preview=False, frame_index=meta_frame)
            root.update()
            app.run_analyze(sync=True)
            app.request_preview(sync=True)

        root.update_idletasks()
        root.update()
        app._redraw_canvas()
        root.update_idletasks()
        root.update()
        time.sleep(0.25)

        ok = capture_window_screenshot(root, args.screenshot_out)
        root.destroy()
        return 0 if ok else 1

    if args.input:
        app.load_video(args.input, auto_preview=True, frame_index=args.preview_frame)

    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
