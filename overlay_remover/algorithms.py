from __future__ import annotations

import threading
import time
from typing import Callable

import cv2
import numpy as np
from scipy.fft import dctn, idctn

from .config import RemovalConfig
from .video_io import (
    FFmpegVideoWriter,
    iter_video_frames,
    probe_video_details,
    read_frame,
    read_frames_by_indices,
    sample_frame_indices,
)


# ------------------------------------------------------------------------------
# Common spatial / ROI / strength helpers
# ------------------------------------------------------------------------------


MIN_ROI_SIZE = 8


def _clamp_roi(
    roi: tuple[int, int, int, int] | None, width: int, height: int
) -> tuple[int, int, int, int] | None:
    if roi is None:
        return None
    x, y, w, h = (int(v) for v in roi)
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(x + w, width)
    y1 = min(y + h, height)
    rw = x1 - x0
    rh = y1 - y0
    if rw <= 0 or rh <= 0:
        raise ValueError(
            f"ROI {(x, y, w, h)} does not overlap frame bounds ({width}x{height})."
        )
    if rw < MIN_ROI_SIZE or rh < MIN_ROI_SIZE:
        raise ValueError(
            f"ROI {(x, y, w, h)} clamped to {rw}x{rh} is smaller than minimum "
            f"{MIN_ROI_SIZE}x{MIN_ROI_SIZE} pixels."
        )
    return (x0, y0, rw, rh)


def _apply_roi_feather(
    original: np.ndarray,
    cleaned: np.ndarray,
    roi: tuple[int, int, int, int] | None,
    feather_px: int = 8,
) -> np.ndarray:
    """Blend `cleaned` into `original` inside `roi` with soft inner feathering.

    Pixels strictly outside `roi` stay bit-for-bit identical to `original`.
    """
    if roi is None:
        return cleaned
    h, w = original.shape[:2]
    clamped = _clamp_roi(roi, w, h)
    if clamped is None:
        return cleaned
    x, y, rw, rh = clamped

    out = original.copy()
    sub_orig = original[y : y + rh, x : x + rw].astype(np.float32)
    sub_clean = cleaned[y : y + rh, x : x + rw].astype(np.float32)

    f = min(int(feather_px), max(0, rw // 8), max(0, rh // 8))
    if f <= 1:
        out[y : y + rh, x : x + rw] = cleaned[y : y + rh, x : x + rw]
        return out

    wy = np.ones(rh, dtype=np.float32)
    wx = np.ones(rw, dtype=np.float32)
    t = np.linspace(0.0, 1.0, f + 2, dtype=np.float32)[1:-1]
    ramp = 0.5 - 0.5 * np.cos(np.pi * t)
    wy[:f] = ramp
    wy[-f:] = ramp[::-1]
    wx[:f] = ramp
    wx[-f:] = ramp[::-1]
    mask = (wy[:, None] * wx[None, :])[:, :, None]

    blended = sub_orig * (1.0 - mask) + sub_clean * mask
    out[y : y + rh, x : x + rw] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def _apply_strength(
    original_f: np.ndarray, cleaned_f: np.ndarray, strength: float
) -> np.ndarray:
    s = float(strength)
    if abs(s - 1.0) < 1e-4:
        return cleaned_f
    if s <= 1e-4:
        return original_f
    return np.clip(original_f + s * (cleaned_f - original_f), 0.0, 1.0)


def _to_uint8(frame_f: np.ndarray) -> np.ndarray:
    return np.clip(np.round(frame_f * 255.0), 0, 255).astype(np.uint8)


def _use_torch_gpu(device: str, n_pixels: int) -> bool:
    if device == "cpu":
        return False
    if device == "auto" and n_pixels < 1_000_000:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ------------------------------------------------------------------------------
# Mode A ("still"): Gradient-Domain DCT-II Poisson + Temporal Range Unblending
# ------------------------------------------------------------------------------


def _poisson_solve_dct(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Solve div(grad W) = d/dx(gx) + d/dy(gy) with Neumann BC via DCT-II."""
    h, w = gx.shape[:2]
    div = np.zeros_like(gx, dtype=np.float32)
    div[:, 0] = gx[:, 0]
    div[:, 1:-1] = gx[:, 1:-1] - gx[:, :-2]
    div[:, -1] = -gx[:, -2]
    div[0, :] += gy[0, :]
    div[1:-1, :] += gy[1:-1, :] - gy[:-2, :]
    div[-1, :] += -gy[-2, :]

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    denom = (2.0 * np.cos(np.pi * xx / w) - 2.0) + (2.0 * np.cos(np.pi * yy / h) - 2.0)
    denom[0, 0] = 1.0

    out = np.empty_like(gx, dtype=np.float32)
    for c in range(gx.shape[2]):
        rhs = dctn(div[..., c], type=2, norm="ortho")
        sol = rhs / denom
        sol[0, 0] = 0.0
        out[..., c] = idctn(sol, type=2, norm="ortho")
    return out


def _fit_still_model(sub: np.ndarray) -> dict:
    """Estimate static overlay W0, DC floor c0, auto blend mode, and auto opacity."""
    _, h, w, _ = sub.shape
    gx = np.zeros_like(sub, dtype=np.float32)
    gy = np.zeros_like(sub, dtype=np.float32)
    gx[:, :, :-1, :] = sub[:, :, 1:, :] - sub[:, :, :-1, :]
    gy[:, :-1, :, :] = sub[:, 1:, :, :] - sub[:, :-1, :, :]

    med_gx = np.median(gx, axis=0)
    med_gy = np.median(gy, axis=0)

    # Remove tiny global slope bias from panning smooth backgrounds before Poisson integration
    bias_x = np.median(med_gx.reshape(-1, 3), axis=0)
    bias_y = np.median(med_gy.reshape(-1, 3), axis=0)
    med_gx = med_gx - np.clip(bias_x, -0.005, 0.005)[None, None, :]
    med_gy = med_gy - np.clip(bias_y, -0.005, 0.005)[None, None, :]

    mag = np.sqrt(med_gx * med_gx + med_gy * med_gy)
    med_gx = np.where(mag > 0.004, med_gx, 0.0).astype(np.float32)
    med_gy = np.where(mag > 0.004, med_gy, 0.0).astype(np.float32)

    w0 = _poisson_solve_dct(med_gx, med_gy)

    r_sub = sub - w0[None, ...]
    t_std = np.std(sub, axis=0).mean(axis=-1)
    mov = t_std > 0.02
    if int(np.sum(mov)) < 100:
        mov = np.ones((h, w), dtype=bool)

    r_lo = np.percentile(r_sub[:, mov, :], 0.5, axis=(0, 1)).astype(np.float32)
    r_hi = np.percentile(r_sub[:, mov, :], 99.5, axis=(0, 1)).astype(np.float32)
    dyn_range = float(np.median(r_hi - r_lo))

    w_p25 = np.percentile(w0.reshape(-1, 3), 25.0, axis=0).astype(np.float32)
    w_p99 = np.percentile(w0.reshape(-1, 3), 99.5, axis=0).astype(np.float32)
    w_base = np.maximum(w_p25, -0.05).astype(np.float32)
    w_span = float(np.median(w_p99 - w_base))
    w_pos = np.clip(w0 - w_base[None, None, :], 0.0, 0.95).astype(np.float32)

    w_luma = w0.mean(axis=-1)[mov]
    s_luma = t_std[mov]
    if float(np.std(w_luma)) > 1e-4 and float(np.std(s_luma)) > 1e-4:
        corr_ws = float(np.corrcoef(w_luma, s_luma)[0, 1])
    else:
        corr_ws = 0.0

    w_hi_thr = float(np.percentile(w_luma, 88.0))
    w_lo_thr = float(np.percentile(w_luma, 45.0))
    hi_m = w_luma >= w_hi_thr
    lo_m = w_luma <= w_lo_thr
    std_ratio = (
        float(np.median(s_luma[hi_m]) / (np.median(s_luma[lo_m]) + 1e-5))
        if (int(np.sum(hi_m)) > 30 and int(np.sum(lo_m)) > 30)
        else 1.0
    )

    sub_p995 = float(np.percentile(sub, 99.5))

    if corr_ws < -0.15 or (corr_ws < -0.06 and std_ratio < 0.88):
        blend_auto = "screen"
    elif dyn_range >= 0.88 or (sub_p995 >= 0.975 and float(np.max(r_hi)) >= 0.84):
        blend_auto = "additive"
    else:
        blend_auto = "alpha"

    mean_b_approx = float(np.clip(np.mean(sub), 0.15, 0.75))
    w_scr_pos = np.clip(
        np.maximum(w0, 0.0) / max(1.0 - mean_b_approx, 0.30), 0.0, 0.88
    ).astype(np.float32)

    a_from_dyn = float(np.clip(1.0 - dyn_range / 0.96, 0.05, 0.85))
    a_from_w = float(np.clip(w_span / 0.85, 0.05, 0.85))
    if blend_auto == "alpha":
        opacity_auto = (
            float(np.clip(min(a_from_dyn, a_from_w * 1.15), 0.05, 0.85))
            if (w_span > 0.06 and float(np.mean(r_lo)) > 0.12)
            else a_from_dyn
        )
    elif blend_auto == "screen":
        opacity_auto = float(np.clip(np.percentile(w_scr_pos, 99.5), 0.05, 0.85))
    else:
        opacity_auto = float(np.clip(np.percentile(w_pos, 99.5), 0.05, 0.85))

    return {
        "w0": w0,
        "w_p01": w_base,
        "w_pos": w_pos,
        "w_scr_pos": w_scr_pos,
        "r_lo": r_lo,
        "r_hi": r_hi,
        "blend_auto": blend_auto,
        "opacity_auto": opacity_auto,
        "dyn_range": dyn_range,
        "corr_ws": corr_ws,
    }


def _apply_still_model_frame(
    frame_f: np.ndarray,
    model: dict,
    blend_mode: str,
    opacity: float | None,
    strength: float,
) -> tuple[np.ndarray, str, float]:
    blend_used = model["blend_auto"] if blend_mode == "auto" else blend_mode
    a_auto = float(model["opacity_auto"])
    a_used = a_auto if opacity is None else float(np.clip(opacity, 0.01, 0.92))
    r_lo = model["r_lo"]
    r_hi = model["r_hi"]
    w0 = model["w0"]
    w_base = model["w_p01"]

    if blend_used == "alpha":
        lo_b = r_hi - (1.0 - a_used)
        hi_b = r_lo
        c0_mid = 0.5 * (lo_b + hi_b)
        c0 = np.clip(c0_mid, -w_base, np.maximum(-w_base, hi_b)).astype(np.float32)
        w_eff = np.clip(w0 + c0[None, None, :], 0.0, 0.92)
        denom = max(1.0 - a_used, 0.10)
        cleaned_f = np.clip((frame_f - w_eff) / denom, 0.0, 1.0)
    elif blend_used == "screen":
        scale = (a_used / max(a_auto, 0.05)) if opacity is not None else 1.0
        base_haze = np.clip(0.5 * (r_lo + (r_hi - 1.0)), 0.0, 0.10).astype(np.float32)
        w_eff = np.clip((model["w_scr_pos"] + base_haze[None, None, :]) * scale, 0.0, 0.88)
        cleaned_f = np.clip((frame_f - w_eff) / np.maximum(1.0 - w_eff, 0.12), 0.0, 1.0)
    else:  # additive
        scale = (a_used / max(a_auto, 0.05)) if opacity is not None else 1.0
        base_add = np.clip(0.5 * (r_lo + (r_hi - 1.0)), 0.0, 0.15).astype(np.float32)
        w_eff = np.clip((np.maximum(w0, 0.0) + base_add[None, None, :]) * scale, 0.0, 0.95)
        cleaned_f = np.clip(frame_f - w_eff, 0.0, 1.0)

    cleaned_f = _apply_strength(frame_f, cleaned_f, strength)
    return cleaned_f, blend_used, a_used


# ------------------------------------------------------------------------------
# Mode B ("video"): Streak-Blind Coarse+Fine Motion-Compensated Adaptive Quantile
# ------------------------------------------------------------------------------


def _warp_np(
    img: np.ndarray, flow: np.ndarray, gx: np.ndarray, gy: np.ndarray
) -> np.ndarray:
    return cv2.remap(
        img,
        gx + flow[..., 0],
        gy + flow[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _upsample_flow_np(fl_s: np.ndarray, h: int, w: int) -> np.ndarray:
    sh, sw = fl_s.shape[:2]
    if sh == h and sw == w:
        return fl_s
    fl = cv2.resize(fl_s, (w, h), interpolation=cv2.INTER_LINEAR)
    fl[..., 0] *= w / float(sw)
    fl[..., 1] *= h / float(sh)
    return fl


def _compose_flow(
    f1: np.ndarray, f2: np.ndarray, gx: np.ndarray, gy: np.ndarray
) -> np.ndarray:
    """Compose flow f1 (A -> B) followed by f2 (B -> C) to obtain A -> C."""
    mx = gx + f1[..., 0]
    my = gy + f1[..., 1]
    w2x = cv2.remap(f2[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w2y = cv2.remap(f2[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = np.empty_like(f1)
    out[..., 0] = f1[..., 0] + w2x
    out[..., 1] = f1[..., 1] + w2y
    return out


def _fb_consistency(
    fl_f: np.ndarray,
    fl_b: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    sw: int,
    sh: int,
    dilate_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute in-bounds mask and dilated forward-backward cycle error."""
    mx = gx + fl_f[..., 0]
    my = gy + fl_f[..., 1]
    in_b = ((mx >= 0.0) & (mx <= sw - 1.0) & (my >= 0.0) & (my <= sh - 1.0)).astype(
        np.float32
    )
    bx = cv2.remap(fl_b[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    by = cv2.remap(fl_b[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.hypot(fl_f[..., 0] + bx, fl_f[..., 1] + by).astype(np.float32)
    if dilate_k >= 3:
        fb_err = cv2.dilate(fb_err, np.ones((dilate_k, dilate_k), dtype=np.uint8))
    return in_b, fb_err


def _flow_smooth_gate(fl: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Downweight pixels on sharp flow discontinuities (moving limb boundaries)."""
    dx = cv2.Sobel(fl[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(fl[..., 1], cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(dx, dy).astype(np.float32)
    mag = cv2.dilate(mag, np.ones((5, 5), dtype=np.uint8))
    return np.exp(-((mag / float(sigma)) ** 2)).astype(np.float32)


def _local_stats(gray_f: np.ndarray, ksize: int) -> tuple[np.ndarray, np.ndarray]:
    mu = cv2.boxFilter(gray_f, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(
        gray_f * gray_f, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT
    )
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0.0) + 1e-6).astype(np.float32)
    return mu, sd


def _patch_ncc_gate(
    g_ref: np.ndarray,
    mu_ref: np.ndarray,
    sd_ref: np.ndarray,
    g_cand: np.ndarray,
    ksize: int,
    ncc_floor: float = 0.35,
    tex_thresh: float = 0.014,
) -> np.ndarray:
    """Brightness-offset-invariant local structure gate (rejects smooth wall on textured cat fur!)."""
    mu_c, sd_c = _local_stats(g_cand, ksize)
    cov = (
        cv2.boxFilter(
            g_ref * g_cand, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT
        )
        - mu_ref * mu_c
    )
    ncc = cov / (sd_ref * sd_c + 1e-5)
    max_sd = np.maximum(sd_ref, sd_c)
    textured = np.clip((max_sd - tex_thresh) / max(tex_thresh * 1.5, 1e-4), 0.0, 1.0)
    w_tex = np.clip((ncc - ncc_floor) / max(0.85 - ncc_floor, 0.1), 0.0, 1.0)
    sd_ratio = np.minimum(sd_ref, sd_c) / (max_sd + 1e-4)
    w_var = (1.0 - textured) + textured * np.clip((sd_ratio - 0.20) / 0.45, 0.0, 1.0)
    return (((1.0 - textured) + textured * w_tex) * w_var).astype(np.float32)


def _streak_blind_gray(frame_f: np.ndarray, open_k: int = 9, blur_sigma: float = 2.2) -> np.ndarray:
    """Suppress bright thin streaks/sparkles via morphological opening + blur for streak-blind flow."""
    g_u8 = cv2.cvtColor(_to_uint8(frame_f), cv2.COLOR_BGR2GRAY)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    opened = cv2.morphologyEx(g_u8, cv2.MORPH_OPEN, kern)
    if blur_sigma > 0.1:
        k_blur = int(max(3, round(blur_sigma * 3.5) | 1))
        opened = cv2.GaussianBlur(opened, (k_blur, k_blur), blur_sigma)
    return opened


def _luma_weighted_quantile(
    vals: np.ndarray,
    weights: np.ndarray,
    q: float | np.ndarray,
    use_gpu: bool = False,
    min_support: float = 0.0,
) -> np.ndarray:
    """Luminance-coherent weighted quantile with scalar or per-pixel `q(H, W)`.

    Sorts ONCE by luminance and blends coherent full RGB vectors (zero channel-mixing smudges!).
    vals: (N, H, W, 3) float32 BGR
    weights: (N, H, W) float32 >= 0
    q: float or (H, W) float32 in [0.01..0.99]
    min_support: optional minimum cumulative weight before selecting a dark tail value
    """
    n, h, w, _ = vals.shape
    m = h * w
    y = 0.114 * vals[..., 0] + 0.587 * vals[..., 1] + 0.299 * vals[..., 2]

    if isinstance(q, np.ndarray):
        q_flat = np.clip(q.astype(np.float32).reshape(m), 0.01, 0.99)
    else:
        q_flat = np.full(m, float(np.clip(q, 0.01, 0.99)), dtype=np.float32)

    ms = float(max(0.0, min_support))

    if use_gpu:
        try:
            import torch

            y_t = torch.from_numpy(y).to("cuda", non_blocking=True)
            v_t = torch.from_numpy(vals).to("cuda", non_blocking=True)
            w_t = torch.from_numpy(weights).to("cuda", non_blocking=True)
            q_t = torch.from_numpy(q_flat.reshape(h, w)).to("cuda", non_blocking=True)
            _, order = torch.sort(y_t, dim=0)
            w_sorted = torch.gather(w_t, 0, order)
            cdf = torch.cumsum(w_sorted, dim=0)
            total = torch.clamp(cdf[-1], min=1e-6)
            target = q_t * total
            if ms > 0.0:
                target = torch.maximum(target, torch.minimum(torch.full_like(total, ms), 0.48 * total))
            idx = torch.argmax((cdf >= target.unsqueeze(0)).to(torch.int8), dim=0)
            idx_prev = torch.clamp(idx - 1, min=0)

            orig_hi = torch.gather(order, 0, idx.unsqueeze(0)).squeeze(0)
            orig_lo = torch.gather(order, 0, idx_prev.unsqueeze(0)).squeeze(0)
            c_hi = torch.gather(cdf, 0, idx.unsqueeze(0)).squeeze(0)
            w_hi = torch.gather(w_sorted, 0, idx.unsqueeze(0)).squeeze(0)
            c_lo = c_hi - w_hi
            frac = torch.clamp((target - c_lo) / torch.clamp(w_hi, min=1e-6), 0.0, 1.0)
            frac = torch.where(idx == 0, torch.ones_like(frac), frac).unsqueeze(-1)

            oh3 = orig_hi.unsqueeze(0).unsqueeze(-1).expand(1, h, w, 3)
            ol3 = orig_lo.unsqueeze(0).unsqueeze(-1).expand(1, h, w, 3)
            rgb_hi = torch.gather(v_t, 0, oh3).squeeze(0)
            rgb_lo = torch.gather(v_t, 0, ol3).squeeze(0)
            return (rgb_lo + frac * (rgb_hi - rgb_lo)).cpu().numpy()
        except Exception:
            pass

    y_flat = np.ascontiguousarray(np.moveaxis(y, 0, -1).reshape(m, n))
    w_flat = np.ascontiguousarray(np.moveaxis(weights, 0, -1).reshape(m, n))
    order = np.argsort(y_flat, axis=-1)
    w_sorted = np.take_along_axis(w_flat, order, axis=-1)
    cdf = np.cumsum(w_sorted, axis=-1)
    total = np.maximum(cdf[:, -1], 1e-6)
    target = q_flat * total
    if ms > 0.0:
        target = np.maximum(target, np.minimum(ms, 0.48 * total))
    idx = np.argmax(cdf >= target[:, None], axis=-1)
    idx_prev = np.maximum(idx - 1, 0)

    rows = np.arange(m)
    orig_hi = order[rows, idx]
    orig_lo = order[rows, idx_prev]
    c_hi = cdf[rows, idx]
    w_hi = w_sorted[rows, idx]
    c_lo = c_hi - w_hi
    frac = np.clip((target - c_lo) / np.maximum(w_hi, 1e-6), 0.0, 1.0)
    frac = np.where(idx == 0, 1.0, frac)[:, None]

    v_flat = vals.reshape(n, m, 3)
    rgb_hi = v_flat[orig_hi, rows]
    rgb_lo = v_flat[orig_lo, rows]
    out = rgb_lo + frac * (rgb_hi - rgb_lo)
    return out.reshape(h, w, 3).astype(np.float32)


def _estimate_aligned_skewness(
    f_s: np.ndarray,
    g_blind: list[np.ndarray],
    dis_coarse: cv2.DISOpticalFlow,
    gx: np.ndarray,
    gy: np.ndarray,
) -> float:
    """Measure temporal skewness over a WIDE temporal span using streak-blind aligned frames.

    Wide strides prevent wide/blurred bright streaks (which may linger 3-6 consecutive frames)
    from inverting the local median and producing a false negative skew.
    """
    t_len, sh, sw, _ = f_s.shape
    if t_len < 6:
        return 0.0

    # Sample up to 6 anchor reference times across the clip, each aligned to ~8 wide-span partners
    ref_ts = sample_frame_indices(t_len, min(6, max(2, t_len // 12)))
    partner_ids = sample_frame_indices(t_len, min(11, t_len))
    skews: list[float] = []
    pos_vals: list[np.ndarray] = []
    neg_vals: list[np.ndarray] = []

    for t in ref_ts:
        stack_y: list[np.ndarray] = [
            0.114 * f_s[t][..., 0] + 0.587 * f_s[t][..., 1] + 0.299 * f_s[t][..., 2]
        ]
        valid_cnt = np.ones((sh, sw), dtype=np.float32)
        for k in partner_ids:
            if k == t:
                continue
            ff = dis_coarse.calc(g_blind[t], g_blind[k], None)
            fb = dis_coarse.calc(g_blind[k], g_blind[t], None)
            in_b, err = _fb_consistency(ff, fb, gx, gy, sw, sh, dilate_k=1)
            ok = (in_b > 0.5) & (err < 1.35)
            wk = _warp_np(f_s[k], ff, gx, gy)
            yk = 0.114 * wk[..., 0] + 0.587 * wk[..., 1] + 0.299 * wk[..., 2]
            stack_y.append(np.where(ok, yk, np.nan))
            valid_cnt += ok.astype(np.float32)

        if len(stack_y) < 4:
            continue
        arr = np.stack(stack_y, axis=0)
        good_px = valid_cnt >= max(4.0, len(stack_y) * 0.45)
        if int(np.sum(good_px)) < 120:
            continue
        sub_y = arr[:, good_px]
        y_med = np.nanmedian(sub_y, axis=0)
        res = sub_y - y_med[None, :]
        res = res[np.isfinite(res)]
        if res.size < 200:
            continue
        sd = float(np.std(res))
        if sd > 0.008:
            skews.append(float(np.mean((res / sd) ** 3)))
            p_part = res[res > 0.015]
            n_part = -res[res < -0.015]
            if p_part.size > 30:
                pos_vals.append(p_part)
            if n_part.size > 30:
                neg_vals.append(n_part)

    if not skews:
        return 0.0
    med_sk = float(np.median(skews))
    if pos_vals and neg_vals:
        all_p = np.concatenate(pos_vals)
        all_n = np.concatenate(neg_vals)
        tail_ratio = float(np.percentile(all_p, 95) / (np.percentile(all_n, 95) + 1e-5))
        return float(0.6 * med_sk + 0.4 * (tail_ratio - 1.0))
    return med_sk


def _select_global_keyframes(t_len: int, max_k: int = 12) -> list[int]:
    """Select evenly spaced keyframes spanning the entire clip."""
    if t_len < 10:
        return list(range(t_len))
    k = min(max_k, max(6, t_len // 11))
    return sorted({int(round(x)) for x in np.linspace(0, t_len - 1, num=k)})


def _compute_pass4_params(
    f_sample: np.ndarray,
    b_sample: np.ndarray,
    bright_skew: bool,
    roi: tuple[int, int, int, int] | None = None,
) -> dict:
    """Estimate auto blend mode, opacity, and headroom-safe floor from (input, cleaned) samples."""
    if roi is not None:
        h, w = f_sample.shape[1:3]
        clamped = _clamp_roi(roi, w, h)
        if clamped is not None:
            x, y, rw, rh = clamped
            f_sample = f_sample[:, y : y + rh, x : x + rw, :]
            b_sample = b_sample[:, y : y + rh, x : x + rw, :]

    r = f_sample - b_sample
    rmask = (
        (np.max(r, axis=-1) > 0.04)
        if bright_skew
        else (np.max(np.abs(r), axis=-1) > 0.04)
    )
    n_mask = int(np.sum(rmask))
    if n_mask > 300:
        stride = max(1, (n_mask * 3) // 50000)
        b_samp = b_sample[rmask].ravel()[::stride]
        r_samp = r[rmask].ravel()[::stride]
        if float(np.std(b_samp)) > 1e-4 and float(np.std(r_samp)) > 1e-4:
            corr_br = float(np.corrcoef(b_samp, r_samp)[0, 1])
        else:
            corr_br = 0.0
    else:
        corr_br = 0.0

    b_flat = b_sample.reshape(-1, 3)
    b_p005 = np.percentile(b_flat, 0.5, axis=0).astype(np.float32)
    b_p995 = np.percentile(b_flat, 99.5, axis=0).astype(np.float32)
    dyn_range = float(np.median(b_p995 - b_p005))

    if bright_skew:
        r_amp = float(np.percentile(np.maximum(r, 0.0), 99.95))
        a_from_r = float(np.clip(r_amp / 0.98, 0.05, 0.80))
    else:
        r_amp = float(np.percentile(r, 99.0) - np.percentile(r, 1.0))
        a_from_r = float(np.clip(r_amp / 0.88, 0.05, 0.80))

    f_p995 = float(np.percentile(f_sample, 99.5))
    if not bright_skew:
        blend_auto = "alpha"
    elif corr_br < -0.20:
        blend_auto = "screen"
    elif dyn_range >= 0.87 or (f_p995 >= 0.98 and float(np.max(b_p995)) >= 0.88):
        blend_auto = "additive"
    else:
        blend_auto = "alpha"

    a_from_dyn = float(np.clip(1.0 - dyn_range / 0.96, 0.05, 0.80))
    if blend_auto == "alpha":
        # Anchor opacity against full-res residual peak so moderate-contrast scenes don't over-stretch!
        if r_amp > 0.08:
            opacity_auto = float(np.clip(min(a_from_dyn, a_from_r), 0.05, 0.80))
        else:
            opacity_auto = a_from_dyn
    else:
        opacity_auto = float(np.clip(np.percentile(np.maximum(r, 0.0), 99.5), 0.05, 0.80))

    return {
        "blend_auto": blend_auto,
        "opacity_auto": opacity_auto,
        "dyn_range": dyn_range,
        "corr_br": corr_br,
        "floor_bgr": b_p005,
        "ceil_bgr": b_p995,
        "bright_skew": bool(bright_skew),
    }


def _apply_video_unblend(
    orig_f: np.ndarray,
    b_clean_f: np.ndarray,
    p4: dict,
    blend_mode: str,
    opacity: float | None,
    strength: float,
) -> tuple[np.ndarray, str, float]:
    blend_used = p4["blend_auto"] if blend_mode == "auto" else blend_mode
    a_used = (
        float(p4["opacity_auto"])
        if opacity is None
        else float(np.clip(opacity, 0.01, 0.90))
    )
    b_lo = p4["floor_bgr"]
    b_hi = p4.get("ceil_bgr", np.ones(3, dtype=np.float32))
    bright_skew = bool(p4.get("bright_skew", True))

    if blend_used == "alpha":
        lo_b = b_hi - (1.0 - a_used)
        hi_b = b_lo
        f_mid = 0.5 * (lo_b + hi_b)
        if bright_skew:
            f_cap = np.minimum(hi_b, a_used * 0.45)
            floor_eff = np.clip(f_mid, np.maximum(0.0, lo_b), np.maximum(0.0, f_cap))
        else:
            floor_eff = np.clip(f_mid, 0.0, np.minimum(hi_b, a_used * 0.95))
        b_out = np.clip(
            (b_clean_f - floor_eff[None, None, :]) / max(1.0 - a_used, 0.10),
            0.0,
            1.0,
        )
    elif blend_used == "screen":
        scale = (a_used / max(float(p4["opacity_auto"]), 0.05)) if opacity is not None else 1.0
        base_haze = np.clip(
            0.5 * (b_lo + (b_hi - 1.0)), 0.0, np.minimum(b_lo, 0.25 * a_used)
        )
        floor_eff = np.clip(base_haze * scale, 0.0, 0.70)
        b_out = np.clip(
            (b_clean_f - floor_eff[None, None, :])
            / np.maximum(1.0 - floor_eff[None, None, :], 0.15),
            0.0,
            1.0,
        )
    else:  # additive
        scale = (a_used / max(float(p4["opacity_auto"]), 0.05)) if opacity is not None else 1.0
        base_add = np.clip(0.5 * (b_lo + (b_hi - 1.0)), 0.0, np.minimum(b_lo, 0.20))
        floor_eff = np.minimum(base_add * scale, 0.25)
        b_out = np.clip(b_clean_f - floor_eff[None, None, :], 0.0, 1.0)

    b_out = _apply_strength(orig_f, b_out, strength)
    return b_out, blend_used, a_used


class _VideoCleaner:
    """Streak-Blind Coarse+Fine Motion-Compensated Adaptive Quantile Cleaner."""

    def __init__(
        self,
        frames_u8: list[np.ndarray],
        temporal_window: int,
        blend_hint: str = "auto",
        device: str = "auto",
        roi: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.frames_u8 = frames_u8
        self.t_len = len(frames_u8)
        self.h, self.w = frames_u8[0].shape[:2]
        self.temporal_window = int(temporal_window)
        self.use_gpu = _use_torch_gpu(device, self.h * self.w)

        self.gx, self.gy = np.meshgrid(
            np.arange(self.w, dtype=np.float32),
            np.arange(self.h, dtype=np.float32),
        )

        # Working flow resolution (max width 320, never downscaling small clips below native res!)
        scale = min(1.0, 320.0 / max(self.w, 1))
        self.sh = max(48, int(round(self.h * scale)))
        self.sw = max(48, int(round(self.w * scale)))
        self.gx_s, self.gy_s = np.meshgrid(
            np.arange(self.sw, dtype=np.float32),
            np.arange(self.sh, dtype=np.float32),
        )

        self.f_s = np.stack(
            [
                cv2.resize(f, (self.sw, self.sh), interpolation=cv2.INTER_AREA).astype(
                    np.float32
                )
                / 255.0
                for f in frames_u8
            ],
            axis=0,
        )

        # Initial morphological-opening single-frame gray (thin streaks/sparkles removed,
        # cat fur/eyes/ears/walls preserved without over-eroding bright corners/muzzles).
        open_k = 7 if self.sw >= 180 else 5
        g_open = [_streak_blind_gray(f, open_k=open_k, blur_sigma=1.1) for f in self.f_s]
        self.g_open_f = [g.astype(np.float32) / 255.0 for g in g_open]

        self.g_fine = [_streak_blind_gray(f, open_k=5, blur_sigma=0.8) for f in self.f_s]
        self.g_fine_f = [g.astype(np.float32) / 255.0 for g in self.g_fine]
        self.g_fine_grad = [
            (
                cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3),
            )
            for gf in self.g_fine_f
        ]

        # Coarse streak-blind DIS (patchSize=12, finestScale=2) for global & medium hops
        self.dis_coarse = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis_coarse.setFinestScale(2)
        self.dis_coarse.setPatchSize(12)
        self.dis_coarse.setPatchStride(4)

        # Finer DIS (finestScale=1) for adjacent/short hops on fast-moving subjects
        self.dis_fine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis_fine.setFinestScale(1)

        # Wide-span skewness measurement (immune to wide/blurred streaks lingering 3-6 frames!)
        self.skew_score = _estimate_aligned_skewness(
            self.f_s, g_open, self.dis_coarse, self.gx_s, self.gy_s
        )
        self.bright_skew = bool(
            blend_hint in ("screen", "additive") or self.skew_score > 0.14
        )

        # Build sliding-window temporal streak-free proxy B0 with full window width even at
        # clip start/end (erases BOTH thin sparkles AND wide 35px blurred streaks!).
        # Use a tighter radius (6 -> 13 frames) for structure `b0_s` so recently settled subjects
        # (e.g. cat stopping after a pounce) aren't smeared by prior motion, and a wider radius
        # (8 -> 17 frames) for `b0_mot` so slow wide streaks never trigger false foreground motion.
        b0_q = 15.0 if self.bright_skew else 50.0
        b0_rad = max(4, min(6, self.t_len // 4))
        win_len = min(self.t_len, 2 * b0_rad + 1)
        b0_rad_mot = max(4, min(8, self.t_len // 4))
        win_len_mot = min(self.t_len, 2 * b0_rad_mot + 1)
        b0_s = np.empty_like(self.f_s)
        b0_mot = np.empty_like(self.f_s) if (self.bright_skew and b0_rad_mot > b0_rad) else None
        for t in range(self.t_len):
            s0 = max(0, min(t - b0_rad, self.t_len - win_len))
            s1 = min(self.t_len, s0 + win_len)
            b0_s[t] = np.percentile(self.f_s[s0:s1], b0_q, axis=0).astype(np.float32)
            if b0_mot is not None:
                m0 = max(0, min(t - b0_rad_mot, self.t_len - win_len_mot))
                m1 = min(self.t_len, m0 + win_len_mot)
                b0_mot[t] = np.percentile(self.f_s[m0:m1], b0_q, axis=0).astype(np.float32)

        b0_grays = [
            cv2.GaussianBlur(cv2.cvtColor(_to_uint8(b), cv2.COLOR_BGR2GRAY), (5, 5), 1.0)
            for b in b0_s
        ]
        self.b0_y = [g.astype(np.float32) / 255.0 for g in b0_grays]

        # Compute streak-clamped gray ONLY for streak-immune fg_motion detection!
        # Keep self.g_fine crisp single-frame (unclamped) so short-hop flow tracks moving bright
        # faces/chests cleanly without ever being erased by darker background in B0.
        if self.bright_skew:
            b0_for_mot = b0_mot if b0_mot is not None else b0_s
            g_mot_src = [
                cv2.GaussianBlur(
                    cv2.cvtColor(
                        _to_uint8(np.minimum(self.f_s[t], b0_for_mot[t])),
                        cv2.COLOR_BGR2GRAY,
                    ),
                    (3, 3),
                    0.7,
                )
                for t in range(self.t_len)
            ]
        else:
            g_mot_src = self.g_fine

        # Adjacent fine flows on crisp single-frame g_fine (for short-hop tracking)
        # and streak-clamped flows (strictly for foreground motion mask fg_motion)
        self.fg_motion = np.zeros((self.t_len, self.sh, self.sw), dtype=np.float32)
        if self.t_len >= 2:
            self.adj_f_fine = np.empty((self.t_len - 1, self.sh, self.sw, 2), dtype=np.float32)
            self.adj_b_fine = np.empty((self.t_len - 1, self.sh, self.sw, 2), dtype=np.float32)
            mot_f = np.empty((self.t_len - 1, self.sh, self.sw, 2), dtype=np.float32)
            mot_b = np.empty((self.t_len - 1, self.sh, self.sw, 2), dtype=np.float32)
            for t in range(self.t_len - 1):
                self.adj_f_fine[t] = self.dis_fine.calc(self.g_fine[t], self.g_fine[t + 1], None)
                self.adj_b_fine[t] = self.dis_fine.calc(self.g_fine[t + 1], self.g_fine[t], None)
                if self.bright_skew:
                    mot_f[t] = self.dis_fine.calc(g_mot_src[t], g_mot_src[t + 1], None)
                    mot_b[t] = self.dis_fine.calc(g_mot_src[t + 1], g_mot_src[t], None)
                else:
                    mot_f[t] = self.adj_f_fine[t]
                    mot_b[t] = self.adj_b_fine[t]
            for t in range(self.t_len):
                mags = []
                if t < self.t_len - 1:
                    fl = mot_f[t]
                    med_x = float(np.median(fl[..., 0]))
                    med_y = float(np.median(fl[..., 1]))
                    mags.append(np.hypot(fl[..., 0] - med_x, fl[..., 1] - med_y))
                if t > 0:
                    fl = mot_b[t - 1]
                    med_x = float(np.median(fl[..., 0]))
                    med_y = float(np.median(fl[..., 1]))
                    mags.append(np.hypot(fl[..., 0] - med_x, fl[..., 1] - med_y))
                if mags:
                    rel = np.maximum(mags[0], mags[-1]) if len(mags) == 2 else mags[0]
                    rel = cv2.medianBlur(rel.astype(np.float32), 5)
                    # Dilate strong (>1.1 px/frame) moving-subject regions with a 23x23 ellipse so
                    # bright cheeks/chests enclosed by moving stripes/ears/paws are protected too,
                    # while 0%-motion clips (steady scenes / slow drift) remain completely unaffected!
                    k_small = np.ones((7, 7), dtype=np.uint8)
                    k_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
                    base_mot = cv2.dilate(rel, k_small)
                    fast_body = cv2.dilate(np.where(rel > 1.05, rel, 0.0).astype(np.float32), k_body)
                    self.fg_motion[t] = np.maximum(base_mot, fast_body)
        else:
            empty = np.zeros((0, self.sh, self.sw, 2), dtype=np.float32)
            self.adj_f_fine = empty
            self.adj_b_fine = empty

        # Hybrid streak-blind grayscale: uses streak-free B0 on steady/panning background & slow
        # subjects, and blends smoothly back to crisp single-frame g_open on fast-moving subjects!
        self.g_blind: list[np.ndarray] = []
        for t in range(self.t_len):
            m_blend = np.clip((self.fg_motion[t] - 0.65) / 1.0, 0.0, 1.0)
            blended_g = (1.0 - m_blend) * b0_grays[t].astype(np.float32) + m_blend * g_open[
                t
            ].astype(np.float32)
            self.g_blind.append(np.clip(np.round(blended_g), 0, 255).astype(np.uint8))

        self.g_blind_f = [g.astype(np.float32) / 255.0 for g in self.g_blind]
        self.g_blind_grad = [
            (
                cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3),
            )
            for gf in self.g_blind_f
        ]
        # Use hybrid streak-blind `g_blind_f` as `g_struct`: 100% streak/sparkle-free on
        # steady/panning background & settled subjects, crisp single-frame `g_open` on moving
        # subjects (protected further by `w_b0`, `w_fg`, and multi-frame consensus `eff_count`).
        self.g_struct = self.g_blind_f
        self.g_struct_stat9 = [_local_stats(gs, 9) for gs in self.g_struct]
        self.g_struct_stat17 = [_local_stats(gs, 17) for gs in self.g_struct]
        self.g_struct_grad = self.g_blind_grad

        # Global keyframes (up to 12 across the clip) + medium strides respecting temporal_window
        self.keyframes = _select_global_keyframes(self.t_len, max_k=12)
        self._coarse_pair_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._frame_clean_cache: dict[int, np.ndarray] = {}

        # Calibrate Pass 4 parameters on 12 full-res sample frames (cached for process_video & preview!)
        p4_ids = sample_frame_indices(self.t_len, min(12, self.t_len))
        f_samps = np.stack([frames_u8[i].astype(np.float32) / 255.0 for i in p4_ids], axis=0)
        b_samps = np.stack(
            [self.clean_frame_raw(i, blend_hint=blend_hint) for i in p4_ids], axis=0
        )
        self.p4_params = _compute_pass4_params(f_samps, b_samps, self.bright_skew, roi=roi)

    def _repair_bg_flow_affine(
        self,
        i: int,
        j: int,
        fl_ij: np.ndarray,
        fl_ji: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Repair DIS optical-flow drift on textureless background walls using global 2D affine motion.

        DIS wanders randomly on flat/smooth walls (producing large false fb_err), while textured
        background anchors lock accurately. Fitting a robust 2D affine model to well-locked
        non-moving pixels and repairing ONLY low-motion, high-fb_err pixels restores clean
        camera alignment across flat walls without ever overriding moving foreground subjects.
        """
        in_b, fb_err = _fb_consistency(
            fl_ij, fl_ji, self.gx_s, self.gy_s, self.sw, self.sh, dilate_k=1
        )
        bg_mask = (in_b > 0.5) & (fb_err < 1.2) & (self.fg_motion[i] < 0.75)
        n_bg = int(np.sum(bg_mask))
        min_pts = max(80, int(0.08 * self.sh * self.sw))
        if n_bg < min_pts:
            return fl_ij, fl_ji

        xs = self.gx_s[bg_mask]
        ys = self.gy_s[bg_mask]
        dx = fl_ij[..., 0][bg_mask]
        dy = fl_ij[..., 1][bg_mask]
        # Subsample for fast robust affine fit (2-step trimmed least squares)
        stride = max(1, n_bg // 1500)
        xs_s, ys_s, dx_s, dy_s = xs[::stride], ys[::stride], dx[::stride], dy[::stride]
        ones = np.ones_like(xs_s)
        a_mat = np.stack([xs_s, ys_s, ones], axis=1)
        try:
            px, _, _, _ = np.linalg.lstsq(a_mat, dx_s, rcond=None)
            py, _, _, _ = np.linalg.lstsq(a_mat, dy_s, rcond=None)
            res = np.hypot(a_mat @ px - dx_s, a_mat @ py - dy_s)
            inl = res < max(1.0, float(np.percentile(res, 65)))
            if int(np.sum(inl)) < 30:
                return fl_ij, fl_ji
            a_in = a_mat[inl]
            px, _, _, _ = np.linalg.lstsq(a_in, dx_s[inl], rcond=None)
            py, _, _, _ = np.linalg.lstsq(a_in, dy_s[inl], rcond=None)
            med_res = float(np.median(np.hypot(a_in @ px - dx_s[inl], a_in @ py - dy_s[inl])))
            if med_res > 1.35:
                return fl_ij, fl_ji
        except np.linalg.LinAlgError:
            return fl_ij, fl_ji

        # Evaluate affine flow field M_ij and exact analytical inverse M_ji
        aff_ij = np.empty_like(fl_ij)
        aff_ij[..., 0] = px[0] * self.gx_s + px[1] * self.gy_s + px[2]
        aff_ij[..., 1] = py[0] * self.gx_s + py[1] * self.gy_s + py[2]

        m_mat = np.array(
            [
                [1.0 + px[0], px[1], px[2]],
                [py[0], 1.0 + py[1], py[2]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        try:
            m_inv = np.linalg.inv(m_mat)
        except np.linalg.LinAlgError:
            return fl_ij, fl_ji

        aff_ji = np.empty_like(fl_ji)
        aff_ji[..., 0] = (
            (m_inv[0, 0] - 1.0) * self.gx_s + m_inv[0, 1] * self.gy_s + m_inv[0, 2]
        ).astype(np.float32)
        aff_ji[..., 1] = (
            m_inv[1, 0] * self.gx_s + (m_inv[1, 1] - 1.0) * self.gy_s + m_inv[1, 2]
        ).astype(np.float32)

        # Blend toward global affine ONLY on stationary/background pixels where DIS drifted!
        bad_ij = np.clip((fb_err - 0.9) / 0.8, 0.0, 1.0) * (self.fg_motion[i] < 0.75)
        bad_ij = cv2.GaussianBlur(bad_ij.astype(np.float32), (5, 5), 1.0)[..., None]
        fl_ij_rep = (1.0 - bad_ij) * fl_ij + bad_ij * aff_ij

        in_b2, fb_err2 = _fb_consistency(
            fl_ji, fl_ij, self.gx_s, self.gy_s, self.sw, self.sh, dilate_k=1
        )
        bad_ji = np.clip((fb_err2 - 0.9) / 0.8, 0.0, 1.0) * (self.fg_motion[j] < 0.75)
        bad_ji = cv2.GaussianBlur(bad_ji.astype(np.float32), (5, 5), 1.0)[..., None]
        fl_ji_rep = (1.0 - bad_ji) * fl_ji + bad_ji * aff_ji
        return fl_ij_rep.astype(np.float32), fl_ji_rep.astype(np.float32)

    def _get_coarse_pair_flow(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        key = (min(a, b), max(a, b))
        pair = self._coarse_pair_cache.get(key)
        if pair is None:
            i, j = key
            fl_ij = self.dis_coarse.calc(self.g_blind[i], self.g_blind[j], None)
            fl_ji = self.dis_coarse.calc(self.g_blind[j], self.g_blind[i], None)
            fl_ij, fl_ji = self._repair_bg_flow_affine(i, j, fl_ij, fl_ji)
            pair = (fl_ij, fl_ji)
            self._coarse_pair_cache[key] = pair
        return pair if a < b else (pair[1], pair[0])

    def _score_short_fine(
        self,
        t: int,
        k: int,
        fl_tk: np.ndarray,
        fl_kt: np.ndarray,
        bright: bool,
    ) -> np.ndarray:
        """Strict fine-scale gate for short chained hops (keeps fast-moving subjects blotch-free)."""
        in_b, fb_err = _fb_consistency(
            fl_tk, fl_kt, self.gx_s, self.gy_s, self.sw, self.sh, dilate_k=5
        )
        # Tighter cycle consistency on fast-moving subject pixels
        fg = self.fg_motion[t]
        fb_cut = np.where(fg > 1.2, 0.65, 1.05)
        fb_sig = np.where(fg > 1.2, 0.35, 0.55)
        w_fb = in_b * (fb_err < fb_cut) * np.exp(-((fb_err / fb_sig) ** 2))
        w_sm = _flow_smooth_gate(fl_tk, sigma=1.4)

        # Crisp single-frame g_fine consistency (never smeared by temporal B0!)
        gw = _warp_np(self.g_fine_f[k], fl_tk, self.gx_s, self.gy_s)
        diff_g = self.g_fine_f[t] - gw
        if bright:
            # Allow g_t noticeably brighter (bright streak on frame t), strictly reject dark misaligned limbs
            pos_d = np.maximum(diff_g, 0.0)
            neg_d = np.maximum(-diff_g, 0.0)
            w_g = (
                np.exp(-((pos_d / 0.26) ** 2))
                * (pos_d < 0.45)
                * np.exp(-((neg_d / 0.08) ** 2))
                * (neg_d < 0.14)
            )
        else:
            ad = np.abs(diff_g)
            w_g = np.exp(-((ad / 0.25) ** 2)) * (ad < 0.42)

        wgx = _warp_np(self.g_fine_grad[k][0], fl_tk, self.gx_s, self.gy_s)
        wgy = _warp_np(self.g_fine_grad[k][1], fl_tk, self.gx_s, self.gy_s)
        g_err = cv2.GaussianBlur(
            np.hypot(wgx - self.g_fine_grad[t][0], wgy - self.g_fine_grad[t][1]),
            (5, 5),
            1.0,
        )
        w_grad = np.exp(-((g_err / 0.10) ** 2))

        conf = (w_fb * w_sm * w_g * w_grad).astype(np.float32)
        return np.where(conf > 0.04, conf, 0.0)

    def _score_wide_coarse(
        self,
        t: int,
        k: int,
        fl_tk: np.ndarray,
        fl_kt: np.ndarray,
        bright: bool,
    ) -> np.ndarray:
        """Pairwise single-frame `g_struct` gate for wide/keyframe candidates.

        Flow `fl_tk` is estimated on streak-blind B0 so DIS never chases wide/thin streaks,
        while candidate validity is ALWAYS scored against single-frame `g_struct` (thin streaks
        opened away + smooth glow subtracted, single-frame cat fur/eyes/edges 100% preserved).
        """
        in_b, fb_err = _fb_consistency(
            fl_tk, fl_kt, self.gx_s, self.gy_s, self.sw, self.sh, dilate_k=3
        )
        w_fb = in_b * (fb_err < 1.50) * np.exp(-((fb_err / 0.78) ** 2))
        w_sm = _flow_smooth_gate(fl_tk, sigma=1.4)

        # Suppress far keyframes & medium coarse hops on fast-moving subject pixels
        w_fg = np.exp(-((self.fg_motion[t] / 0.85) ** 2)) * (self.fg_motion[t] < 1.75)

        # Single-frame g_struct multi-scale NCC + Sobel gradient + brightness check
        gw = _warp_np(self.g_struct[k], fl_tk, self.gx_s, self.gy_s)
        w_n9 = _patch_ncc_gate(
            self.g_struct[t],
            self.g_struct_stat9[t][0],
            self.g_struct_stat9[t][1],
            gw,
            9,
            ncc_floor=0.38,
            tex_thresh=0.014,
        )
        w_n17 = _patch_ncc_gate(
            self.g_struct[t],
            self.g_struct_stat17[t][0],
            self.g_struct_stat17[t][1],
            gw,
            17,
            ncc_floor=0.38,
            tex_thresh=0.014,
        )
        w_ncc = np.minimum(w_n9, w_n17)

        wgx = _warp_np(self.g_struct_grad[k][0], fl_tk, self.gx_s, self.gy_s)
        wgy = _warp_np(self.g_struct_grad[k][1], fl_tk, self.gx_s, self.gy_s)
        g_err = cv2.GaussianBlur(
            np.hypot(wgx - self.g_struct_grad[t][0], wgy - self.g_struct_grad[t][1]),
            (5, 5),
            1.0,
        )
        w_grad = np.exp(-((g_err / 0.085) ** 2))

        diff_g = self.g_struct[t] - gw
        if bright:
            pos_d = np.maximum(diff_g, 0.0)
            neg_d = np.maximum(-diff_g, 0.0)
            w_g = (
                np.exp(-((pos_d / 0.19) ** 2))
                * (pos_d < 0.30)
                * np.exp(-((neg_d / 0.085) ** 2))
                * (neg_d < 0.16)
            )
            # Steady-floor consistency gate: reject distant keyframes whose local streak-free
            # luminance b0_y[k] is much darker than frame t's own streak-free floor b0_y[t]
            # (prevents dark background walls/doorways from ever overwriting bright walls or
            # paused subjects at frame boundaries!).
            b0_wk = _warp_np(self.b0_y[k], fl_tk, self.gx_s, self.gy_s)
            b0_drop = np.maximum(self.b0_y[t] - b0_wk, 0.0)
            w_b0 = np.exp(-((b0_drop / 0.10) ** 2)) * (b0_drop < 0.18)
            w_g = w_g * w_b0
        else:
            ad = np.abs(diff_g)
            w_g = np.exp(-((ad / 0.25) ** 2)) * (ad < 0.42)

        conf = (w_fb * w_sm * w_fg * w_ncc * w_grad * w_g).astype(np.float32)
        return np.where(conf > 0.04, conf, 0.0)

    def clean_frame_raw(self, t: int, blend_hint: str = "auto") -> np.ndarray:
        """Return streak-suppressed full-res float32 frame BEFORE Pass 4 unblending."""
        t = max(0, min(int(t), self.t_len - 1))
        cached = self._frame_clean_cache.get(t)
        if cached is not None:
            return cached

        orig_f = self.frames_u8[t].astype(np.float32) / 255.0
        if self.t_len <= 1:
            return orig_f

        bright = bool(blend_hint in ("screen", "additive") or self.bright_skew)

        # Motion-adaptive self-weight: modest (0.24) on steady/background so streaks vanish,
        # higher (up to 0.62) on fast-moving subject limbs so occlusions stay razor-sharp!
        fg_full = cv2.resize(
            self.fg_motion[t], (self.w, self.h), interpolation=cv2.INTER_LINEAR
        )
        fg_frac = np.clip((fg_full - 0.65) / 1.25, 0.0, 1.0)
        w_self = (0.24 + 0.38 * fg_frac).astype(np.float32)

        cands: list[np.ndarray] = [orig_f]
        wts: list[np.ndarray] = [w_self]
        added_frames: set[int] = {t}

        # 1. Fine chained short hops (±1, ±2, ±4) -> tracks fast-moving subjects cleanly
        half = max(2, self.temporal_window // 2)
        fine_steps = [s for s in (1, 2, 4) if s <= half]
        max_fine = max(fine_steps) if fine_steps else 1
        for direction in (1, -1):
            fa = np.zeros((self.sh, self.sw, 2), dtype=np.float32)
            fb = np.zeros((self.sh, self.sw, 2), dtype=np.float32)
            for step in range(1, max_fine + 1):
                k = t + direction * step
                if k < 0 or k >= self.t_len:
                    break
                sf = self.adj_f_fine[k - 1] if direction == 1 else self.adj_b_fine[k]
                sb = self.adj_b_fine[k - 1] if direction == 1 else self.adj_f_fine[k]
                if step == 1:
                    fa = sf.copy()
                    fb = sb.copy()
                else:
                    fa = _compose_flow(fa, sf, self.gx_s, self.gy_s)
                    fb = _compose_flow(sb, fb, self.gx_s, self.gy_s)

                if step in fine_steps and k not in added_frames:
                    conf_s = self._score_short_fine(t, k, fa, fb, bright=bright)
                    if float(np.max(conf_s)) > 0.04:
                        fl_full = _upsample_flow_np(fa, self.h, self.w)
                        conf_full = cv2.resize(
                            conf_s, (self.w, self.h), interpolation=cv2.INTER_LINEAR
                        )
                        k_f = self.frames_u8[k].astype(np.float32) / 255.0
                        warped = _warp_np(k_f, fl_full, self.gx, self.gy)
                        if bright:
                            # One-sided non-increase guard ONLY (rejects brighter moving objects,
                            # NEVER rejects a cleaner darker background/subject pixel!)
                            up_exc = np.maximum(np.max(warped - orig_f, axis=-1) - 0.025, 0.0)
                            conf_full = conf_full * np.exp(-((up_exc / 0.055) ** 2))
                        cands.append(warped)
                        wts.append(conf_full.astype(np.float32))
                        added_frames.add(k)

        # 2. Coarse streak-blind medium hops (±7, ±12) + global keyframes across entire clip!
        coarse_targets: list[int] = []
        for d in (max(6, half), max(11, int(half * 1.6))):
            if d < self.t_len:
                if t + d < self.t_len:
                    coarse_targets.append(t + d)
                if t - d >= 0:
                    coarse_targets.append(t - d)
        for kf in self.keyframes:
            if abs(kf - t) > 5:
                coarse_targets.append(kf)

        for k in coarse_targets:
            if k in added_frames:
                continue
            added_frames.add(k)
            fl_tk, fl_kt = self._get_coarse_pair_flow(t, k)
            conf_s = self._score_wide_coarse(t, k, fl_tk, fl_kt, bright=bright)
            if float(np.max(conf_s)) > 0.04:
                fl_full = _upsample_flow_np(fl_tk, self.h, self.w)
                conf_full = cv2.resize(
                    conf_s, (self.w, self.h), interpolation=cv2.INTER_LINEAR
                )
                k_f = self.frames_u8[k].astype(np.float32) / 255.0
                warped = _warp_np(k_f, fl_full, self.gx, self.gy)
                if bright:
                    up_exc = np.maximum(np.max(warped - orig_f, axis=-1) - 0.025, 0.0)
                    conf_full = conf_full * np.exp(-((up_exc / 0.055) ** 2))
                cands.append(warped)
                wts.append(conf_full.astype(np.float32))

        cands_arr = np.stack(cands, axis=0)
        wts_arr = np.stack(wts, axis=0)
        if bright:
            # Motion-adaptive quantile with consensus protection:
            # 1) min_support=0.38 ensures a single dark misaligned candidate (w <= 0.35) can
            #    never sit at the quantile boundary.
            # 2) eff_count caps every neighbor's vote at 0.35 so >= 2-3 agreeing clean frames
            #    are required before modifying orig_f (eliminates 100% of single-frame blotches
            #    on fast-moving or occluded limbs while keeping full streak suppression everywhere
            #    multiple clean frames agree!).
            q_map = (0.17 + 0.13 * fg_frac).astype(np.float32)
            q_out = _luma_weighted_quantile(
                cands_arr, wts_arr, q=q_map, use_gpu=self.use_gpu, min_support=0.38
            )
            if wts_arr.shape[0] > 1:
                eff_count = np.sum(np.minimum(wts_arr[1:], 0.35), axis=0)
                c_cons = cv2.GaussianBlur(
                    np.clip((eff_count - 0.36) / 0.55, 0.0, 1.0).astype(np.float32),
                    (5, 5),
                    1.0,
                )
                cleaned_raw = np.clip(
                    orig_f + c_cons[..., None] * (q_out - orig_f), 0.0, 1.0
                ).astype(np.float32)
            else:
                cleaned_raw = orig_f
        else:
            w_sum = np.maximum(np.sum(wts_arr, axis=0, keepdims=True), 1e-6)
            cleaned_raw = np.sum(cands_arr * wts_arr[..., None], axis=0) / w_sum[0, ..., None]
            cleaned_raw = np.clip(cleaned_raw, 0.0, 1.0).astype(np.float32)

        if len(self._frame_clean_cache) < 32:
            self._frame_clean_cache[t] = cleaned_raw
        return cleaned_raw


# ------------------------------------------------------------------------------
# Auto-detection: detect_overlay_profile
# ------------------------------------------------------------------------------


def _detect_mode_from_stack(sub: np.ndarray) -> tuple[str, float, dict]:
    """Classify 'still' vs 'video' overlay using temporal gradient median/mean ratio."""
    t_std = np.std(sub, axis=0).mean(axis=-1)
    mov = t_std > 0.025
    if int(np.sum(mov)) < 100:
        return "still", 0.55, {"p95_grad_ratio": 0.0, "mean_grad_ratio": 0.0, "mov_frac": 0.0}

    gx = np.zeros_like(sub, dtype=np.float32)
    gy = np.zeros_like(sub, dtype=np.float32)
    gx[:, :, :-1, :] = sub[:, :, 1:, :] - sub[:, :, :-1, :]
    gy[:, :-1, :, :] = sub[:, 1:, :, :] - sub[:, :-1, :, :]

    med_g = np.sqrt(np.median(gx, axis=0) ** 2 + np.median(gy, axis=0) ** 2).mean(axis=-1)
    mean_g = np.mean(np.sqrt(gx * gx + gy * gy), axis=0).mean(axis=-1)
    ratio_map = med_g / (mean_g + 0.01)

    p95_ratio = float(np.percentile(ratio_map[mov], 95.0))
    mean_ratio = float(np.mean(ratio_map[mov]))

    if p95_ratio > 0.32 or mean_ratio > 0.20:
        mode = "still"
        margin = max((p95_ratio - 0.32) / 0.25, (mean_ratio - 0.20) / 0.15)
        conf = float(np.clip(0.65 + 0.30 * margin, 0.60, 0.96))
    else:
        mode = "video"
        margin = min((0.32 - p95_ratio) / 0.20, (0.20 - mean_ratio) / 0.15)
        conf = float(np.clip(0.65 + 0.30 * max(margin, 0.0), 0.60, 0.96))

    return mode, conf, {
        "p95_grad_ratio": round(p95_ratio, 4),
        "mean_grad_ratio": round(mean_ratio, 4),
        "mov_frac": round(float(np.mean(mov)), 4),
    }


def detect_overlay_profile(path: str, sample_frames: int = 40) -> dict:
    """Auto-detect overlay type ('still' vs 'video'), blend mode, and opacity."""
    meta, _ = probe_video_details(path)
    indices = sample_frame_indices(meta["frame_count"], max(8, int(sample_frames)))
    pairs = read_frames_by_indices(path, indices)
    if not pairs:
        raise ValueError(f"No readable frames found in {path!r}")

    sub = np.stack([frm.astype(np.float32) / 255.0 for _, frm in pairs], axis=0)
    mode, confidence, m_stats = _detect_mode_from_stack(sub)

    if mode == "still":
        model = _fit_still_model(sub)
        blend_mode = model["blend_auto"]
        opacity = float(model["opacity_auto"])
        summary = (
            f"Detected static ('still') {blend_mode} overlay at ~{opacity * 100:.0f}% opacity "
            f"(p95_grad_ratio={m_stats['p95_grad_ratio']:.3f}, dyn_range={model['dyn_range']:.3f})."
        )
    else:
        # Fast streak-blind coarse analysis on the sampled frames
        _, h, w, _ = sub.shape
        scale = min(0.40, 256.0 / max(w, 1))
        sh, sw = max(48, int(round(h * scale))), max(48, int(round(w * scale)))
        sub_s = np.stack(
            [cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) for f in sub], axis=0
        )
        open_k = 9 if sw >= 200 else 7
        g_blind = [_streak_blind_gray(f, open_k=open_k, blur_sigma=2.0) for f in sub_s]
        dis_c = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        dis_c.setFinestScale(2)
        dis_c.setPatchSize(12)
        dis_c.setPatchStride(4)
        gx_s, gy_s = np.meshgrid(
            np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32)
        )
        skew = _estimate_aligned_skewness(sub_s, g_blind, dis_c, gx_s, gy_s)
        bright_skew = skew > 0.14

        # Clean 6 full-res sampled frames using coarse alignment to measure accurate Pass 4 stats
        k_len = len(sub)
        ref_ids = sample_frame_indices(k_len, min(6, k_len))
        partner_ids = sample_frame_indices(k_len, min(10, k_len))
        gx_f, gy_f = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
        f_list, b_list = [], []
        for t in ref_ids:
            obs = sub[t]
            cands = [obs]
            wts = [np.full((h, w), 0.25, dtype=np.float32)]
            for k in partner_ids:
                if k == t:
                    continue
                ff = dis_c.calc(g_blind[t], g_blind[k], None)
                fb = dis_c.calc(g_blind[k], g_blind[t], None)
                in_b, err = _fb_consistency(ff, fb, gx_s, gy_s, sw, sh, dilate_k=3)
                cs = (in_b * (err < 1.35) * np.exp(-((err / 0.65) ** 2))).astype(np.float32)
                if float(np.max(cs)) < 0.05:
                    continue
                fl_full = _upsample_flow_np(ff, h, w)
                cf = cv2.resize(cs, (w, h), interpolation=cv2.INTER_LINEAR)
                wk = _warp_np(sub[k], fl_full, gx_f, gy_f)
                if bright_skew:
                    up_exc = np.maximum(np.max(wk - obs, axis=-1) - 0.025, 0.0)
                    cf = cf * np.exp(-((up_exc / 0.055) ** 2))
                cands.append(wk)
                wts.append(cf.astype(np.float32))
            c_arr = np.stack(cands, axis=0)
            w_arr = np.stack(wts, axis=0)
            if bright_skew:
                b_est = _luma_weighted_quantile(c_arr, w_arr, q=0.14, use_gpu=False)
            else:
                b_est = np.sum(c_arr * w_arr[..., None], axis=0) / np.maximum(
                    np.sum(w_arr, axis=0)[..., None], 1e-6
                )
            f_list.append(obs)
            b_list.append(b_est)

        p4 = _compute_pass4_params(
            np.stack(f_list, axis=0), np.stack(b_list, axis=0), bright_skew
        )
        blend_mode = p4["blend_auto"]
        opacity = float(p4["opacity_auto"])
        kind_desc = "bright-skewed moving" if bright_skew else "balanced moving"
        summary = (
            f"Detected {kind_desc} ('video') {blend_mode} overlay at ~{opacity * 100:.0f}% opacity "
            f"(p95_grad_ratio={m_stats['p95_grad_ratio']:.3f}, skew={skew:.2f}, "
            f"dyn_range={p4['dyn_range']:.3f})."
        )

    return {
        "mode": str(mode),
        "blend_mode": str(blend_mode),
        "opacity": round(float(opacity), 3),
        "confidence": round(float(confidence), 3),
        "summary": summary,
    }


# ------------------------------------------------------------------------------
# Public preview_frame and process_video
# ------------------------------------------------------------------------------


def _ensure_preview_cache(
    input_path: str, config: RemovalConfig, cache: dict
) -> tuple[dict, str]:
    """Populate/reuse cache for fast frame scrubbing and slider tuning."""
    if cache.get("path") != input_path:
        cache.clear()
        cache["path"] = input_path
        meta, _ = probe_video_details(input_path)
        cache["meta"] = meta
        cache["profile"] = detect_overlay_profile(input_path)

    profile = cache["profile"]
    mode = profile["mode"] if config.mode == "auto" else config.mode
    meta = cache["meta"]
    roi_clamped = _clamp_roi(config.roi, meta["width"], meta["height"])

    if mode == "still":
        if cache.get("still_model_roi") != roi_clamped or "still_model" not in cache:
            indices = sample_frame_indices(meta["frame_count"], 60)
            pairs = read_frames_by_indices(input_path, indices)
            sub = np.stack([frm.astype(np.float32) / 255.0 for _, frm in pairs], axis=0)
            if roi_clamped is not None:
                x, y, rw, rh = roi_clamped
                sub_fit = sub[:, y : y + rh, x : x + rw, :]
            else:
                sub_fit = sub
            cache["still_model"] = _fit_still_model(sub_fit)
            cache["still_model_roi"] = roi_clamped
    else:
        win_key = (
            config.temporal_window,
            config.blend_mode in ("screen", "additive"),
            config.device,
            roi_clamped,
        )
        if cache.get("video_cleaner_key") != win_key:
            frames = [frm for _, frm in iter_video_frames(input_path)]
            if not frames:
                raise ValueError(f"No readable frames found in {input_path!r}")
            cache["video_cleaner"] = _VideoCleaner(
                frames,
                temporal_window=config.temporal_window,
                blend_hint=config.blend_mode,
                device=config.device,
                roi=roi_clamped,
            )
            cache["video_cleaner_key"] = win_key

    return profile, mode


def preview_frame(
    input_path: str,
    frame_index: int,
    config: RemovalConfig,
    cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render before/after preview for a single frame, reusing `cache` across calls."""
    if frame_index < 0:
        raise ValueError(f"frame_index must be >= 0, got {frame_index}")
    if cache is None:
        cache = {}

    profile, mode = _ensure_preview_cache(input_path, config, cache)
    meta = cache["meta"]
    clamped_idx = max(0, min(int(frame_index), max(0, meta["frame_count"] - 1)))
    roi_clamped = _clamp_roi(config.roi, meta["width"], meta["height"])

    if mode == "still":
        orig = read_frame(input_path, clamped_idx)
        orig_f = orig.astype(np.float32) / 255.0
        if roi_clamped is not None:
            x, y, rw, rh = roi_clamped
            sub_clean, blend_used, opacity_used = _apply_still_model_frame(
                orig_f[y : y + rh, x : x + rw, :],
                cache["still_model"],
                config.blend_mode,
                config.opacity,
                config.strength,
            )
            cleaned_f = orig_f.copy()
            cleaned_f[y : y + rh, x : x + rw, :] = sub_clean
        else:
            cleaned_f, blend_used, opacity_used = _apply_still_model_frame(
                orig_f,
                cache["still_model"],
                config.blend_mode,
                config.opacity,
                config.strength,
            )
    else:
        cleaner: _VideoCleaner = cache["video_cleaner"]
        clamped_idx = max(0, min(clamped_idx, cleaner.t_len - 1))
        orig = cleaner.frames_u8[clamped_idx]
        orig_f = orig.astype(np.float32) / 255.0
        b_raw = cleaner.clean_frame_raw(clamped_idx, blend_hint=config.blend_mode)
        cleaned_f, blend_used, opacity_used = _apply_video_unblend(
            orig_f,
            b_raw,
            cleaner.p4_params,
            config.blend_mode,
            config.opacity,
            config.strength,
        )

    cleaned_u8 = _to_uint8(cleaned_f)
    cleaned_u8 = _apply_roi_feather(orig, cleaned_u8, roi_clamped)

    info = {
        "mode": str(mode),
        "blend_mode": str(blend_used),
        "opacity": round(float(opacity_used), 3),
        "strength": float(config.strength),
        "frame_index": int(clamped_idx),
        "confidence": float(profile.get("confidence", 0.0)),
    }
    return orig, cleaned_u8, info


def process_video(
    input_path: str,
    output_path: str,
    config: RemovalConfig,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Process full MP4 video offline, preserving exact resolution, FPS, and audio."""
    t0 = time.perf_counter()
    meta, fps_rational = probe_video_details(input_path)
    total = max(1, int(meta["frame_count"]))
    first_frame = read_frame(input_path, 0)
    frame_h, frame_w = first_frame.shape[:2]
    roi_clamped = _clamp_roi(config.roi, frame_w, frame_h)

    if progress_cb is not None:
        progress_cb(0, total, "Analyzing overlay profile...")

    if cancel_event is not None and cancel_event.is_set():
        return {
            "output_path": str(output_path),
            "frames_processed": 0,
            "elapsed_sec": float(time.perf_counter() - t0),
            "detected_mode": config.mode,
            "detected_blend": config.blend_mode,
            "estimated_opacity": float(config.opacity or 0.0),
            "audio_preserved": False,
            "cancelled": True,
        }

    if config.mode == "auto":
        profile = detect_overlay_profile(input_path)
        mode = profile["mode"]
    else:
        mode = config.mode

    writer = FFmpegVideoWriter(
        output_path=output_path,
        width=frame_w,
        height=frame_h,
        fps=meta["fps"],
        source_path=input_path,
        preserve_audio=config.preserve_audio,
        has_audio=meta["has_audio"],
        audio_codec=meta.get("audio_codec"),
        fps_rational=fps_rational,
    )

    frames_processed = 0
    cancelled = False
    blend_used = config.blend_mode
    opacity_used = float(config.opacity or 0.0)

    try:
        if mode == "still":
            if progress_cb is not None:
                progress_cb(0, total, "Estimating static overlay via Poisson solver...")
            indices = sample_frame_indices(meta["frame_count"], 60)
            pairs = read_frames_by_indices(input_path, indices)
            if not pairs:
                raise ValueError(f"No readable frames found in {input_path!r}")
            sub = np.stack([frm.astype(np.float32) / 255.0 for _, frm in pairs], axis=0)
            if roi_clamped is not None:
                x, y, rw, rh = roi_clamped
                model = _fit_still_model(sub[:, y : y + rh, x : x + rw, :])
            else:
                model = _fit_still_model(sub)

            for _, frame in iter_video_frames(input_path):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                frame_f = frame.astype(np.float32) / 255.0
                if roi_clamped is not None:
                    x, y, rw, rh = roi_clamped
                    sub_clean, blend_used, opacity_used = _apply_still_model_frame(
                        frame_f[y : y + rh, x : x + rw, :],
                        model,
                        config.blend_mode,
                        config.opacity,
                        config.strength,
                    )
                    cleaned_f = frame_f.copy()
                    cleaned_f[y : y + rh, x : x + rw, :] = sub_clean
                else:
                    cleaned_f, blend_used, opacity_used = _apply_still_model_frame(
                        frame_f, model, config.blend_mode, config.opacity, config.strength
                    )
                cleaned_u8 = _apply_roi_feather(frame, _to_uint8(cleaned_f), roi_clamped)
                writer.write(cleaned_u8)
                frames_processed += 1
                if progress_cb is not None:
                    progress_cb(
                        frames_processed,
                        total,
                        f"Cleaning static overlay ({frames_processed}/{total})",
                    )
        else:
            if progress_cb is not None:
                progress_cb(0, total, "Loading frames and building streak-blind optical flow...")
            frames_u8: list[np.ndarray] = []
            for _, frame in iter_video_frames(input_path):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                frames_u8.append(frame)

            if not cancelled:
                if not frames_u8:
                    raise ValueError(f"No readable frames found in {input_path!r}")
                total = len(frames_u8)
                cleaner = _VideoCleaner(
                    frames_u8,
                    temporal_window=config.temporal_window,
                    blend_hint=config.blend_mode,
                    device=config.device,
                    roi=roi_clamped,
                )

                if not cancelled:
                    p4 = cleaner.p4_params
                    for idx in range(total):
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        orig = frames_u8[idx]
                        orig_f = orig.astype(np.float32) / 255.0
                        b_raw = cleaner.clean_frame_raw(idx, blend_hint=config.blend_mode)
                        cleaned_f, blend_used, opacity_used = _apply_video_unblend(
                            orig_f,
                            b_raw,
                            p4,
                            config.blend_mode,
                            config.opacity,
                            config.strength,
                        )
                        cleaned_u8 = _apply_roi_feather(
                            orig, _to_uint8(cleaned_f), roi_clamped
                        )
                        writer.write(cleaned_u8)
                        frames_processed += 1
                        if progress_cb is not None:
                            progress_cb(
                                frames_processed,
                                total,
                                f"Removing moving overlay ({frames_processed}/{total})",
                            )

        writer.close(commit=not cancelled)
    except Exception:
        writer.abort()
        raise

    return {
        "output_path": str(output_path),
        "frames_processed": int(frames_processed),
        "elapsed_sec": float(time.perf_counter() - t0),
        "detected_mode": str(mode),
        "detected_blend": str(blend_used),
        "estimated_opacity": round(float(opacity_used), 3),
        "audio_preserved": bool(config.preserve_audio and meta["has_audio"] and not cancelled),
        "cancelled": bool(cancelled),
    }
