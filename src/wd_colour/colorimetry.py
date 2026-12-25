from __future__ import annotations

import time
from typing import Any
import colour
import numpy as np
from numpy.typing import NDArray

M_XYZ_TO_SRGB: NDArray[np.float64] = np.array(
    [
        [3.2410, -1.5374, -0.4986],
        [-0.9692, 1.8760, 0.0416],
        [0.0556, -0.2040, 1.0570],
    ],
    dtype=np.float64,
)

WAVE_GRID_NM: NDArray[np.float64] = np.arange(360.0, 831.0, 1.0, dtype=np.float64)
_CMF_RAW: Any = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
CMF_XYZ: NDArray[np.float64] = np.column_stack(
    [
        np.interp(WAVE_GRID_NM, _CMF_RAW.wavelengths, _CMF_RAW.values[:, i])
        for i in range(3)
    ]
)

SKY_LINE_WINDOWS_NM: tuple[tuple[float, float], ...] = (
    (557.0, 558.5),
    (588.2, 590.4),
    (629.3, 630.8),
    (635.7, 637.1),
)

_PS1_CURVES_NM: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "g": (
        np.array([390.0, 405.0, 420.0, 450.0, 480.0, 510.0, 535.0, 548.0, 560.0]),
        np.array([0.00, 0.04, 0.24, 0.36, 0.41, 0.43, 0.38, 0.14, 0.00]),
    ),
    "r": (
        np.array([538.0, 552.0, 570.0, 600.0, 635.0, 668.0, 686.0, 700.0]),
        np.array([0.00, 0.16, 0.43, 0.47, 0.48, 0.45, 0.16, 0.00]),
    ),
    "i": (
        np.array([675.0, 690.0, 715.0, 755.0, 790.0, 814.0, 826.0, 830.0]),
        np.array([0.00, 0.18, 0.45, 0.46, 0.43, 0.22, 0.04, 0.00]),
    ),
}

_T0 = time.perf_counter()


def log(stage: str, msg: str, level: str = "INFO") -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    elapsed = time.perf_counter() - _T0
    print(
        f"{stamp} | {level.upper():<5} | {elapsed:7.1f}s | {stage.lower():<8} | {msg}",
        flush=True,
    )


def as_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def wdj_to_stem(wdj: str) -> str:
    return wdj.replace("+", "p").replace("-", "m")


def xy_to_uv1960(x: np.ndarray | float, y: np.ndarray | float):
    denom = 3.0 - 2.0 * x + 12.0 * y
    return (4.0 * x) / denom, (6.0 * y) / denom


def _build_blackbody_locus() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    temps = np.geomspace(1500.0, 150000.0, 2500)
    w_m = WAVE_GRID_NM[None, :] * 1e-9
    h, c, k_b = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    arg = np.clip((h * c) / (w_m * k_b * temps[:, None]), 1e-6, 700.0)
    xyz = ((1.0 / (w_m**5)) / np.expm1(arg)) @ CMF_XYZ
    xy = xyz[:, :2] / xyz.sum(axis=1, keepdims=True)
    u, v = xy_to_uv1960(xy[:, 0], xy[:, 1])
    return (
        np.asarray(temps, dtype=np.float64),
        np.asarray(xy, dtype=np.float64),
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
    )


BB_TEMPS, BB_XY, BB_U, BB_V = _build_blackbody_locus()


def srgb_oetf(linear_rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    lin = np.clip(linear_rgb, 0.0, 1.0)
    return np.where(
        lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055
    )


def clean_spectrum(
    wave_nm: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray | None = None,
    mask_sky: bool = True,
    max_gap_nm: float = 15.0,
) -> tuple[np.ndarray | None, str]:
    w = np.asarray(wave_nm, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    good = np.isfinite(w) & np.isfinite(f)
    if ivar is not None:
        iv = np.asarray(ivar, dtype=np.float64)
        good &= np.isfinite(iv) & (iv > 0.0)
    if mask_sky:
        for lo, hi in SKY_LINE_WINDOWS_NM:
            good &= ~((w >= lo) & (w <= hi))

    if np.count_nonzero(good & (w >= 380.0) & (w <= 750.0)) < 100:
        return None, "insufficient_valid_pixels"

    w_good, f_good = w[good], f[good]
    if w_good.size > 1 and np.any(np.diff(w_good) < 0.0):
        order = np.argsort(w_good)
        w_good, f_good = w_good[order], f_good[order]

    w_core = w_good[(w_good >= 385.0) & (w_good <= 720.0)]
    if w_core.size < 2 or w_core[0] > 390.0 or w_core[-1] < 700.0:
        return None, "incomplete_visual_coverage"
    if float(np.max(np.diff(w_core))) > max_gap_nm:
        return None, "large_masked_gap"

    f_lin: NDArray[np.float64] = np.interp(
        WAVE_GRID_NM, w_good, f_good, left=float(f_good[0]), right=float(f_good[-1])
    )
    return np.clip(f_lin, 0.0, None), "ok"


def spectrum_to_colour(f_lin_1nm: np.ndarray) -> dict[str, object] | None:
    x_sum, y_sum, z_sum = (float(v) for v in (f_lin_1nm @ CMF_XYZ))
    total = x_sum + y_sum + z_sum
    if total <= 0.0:
        return None
    x, y = x_sum / total, y_sum / total
    u, v = xy_to_uv1960(x, y)

    dists = np.hypot(u - BB_U, v - BB_V)
    idx = int(np.argmin(dists))
    d_uv = float(dists[idx])
    cct = float(BB_TEMPS[idx])
    signed_duv = d_uv if v >= BB_V[idx] else -d_uv

    raw_rgb = M_XYZ_TO_SRGB @ np.array([x_sum, y_sum, z_sum], dtype=np.float64)
    in_gamut = bool(np.all(raw_rgb >= 0.0))
    lin_rgb = np.clip(raw_rgb, 0.0, None)
    peak = float(lin_rgb.max())
    if peak <= 0.0:
        return None
    lin_rgb /= peak

    r255, g255, b255 = (int(val) for val in np.rint(255.0 * srgb_oetf(lin_rgb)))
    return {
        "x": x,
        "y": y,
        "u": float(u),
        "v": float(v),
        "cct_K": cct if d_uv <= 0.01 else np.nan,
        "nearest_bb_K": cct,
        "duv_abs": d_uv,
        "duv_signed": signed_duv,
        "is_outlier": d_uv > 0.01,
        "in_srgb_gamut": in_gamut,
        "R_lin": float(lin_rgb[0]),
        "G_lin": float(lin_rgb[1]),
        "B_lin": float(lin_rgb[2]),
        "green_excess": float(lin_rgb[1] - max(lin_rgb[0], lin_rgb[2])),
        "R_255": r255,
        "G_255": g255,
        "B_255": b255,
        "hex": f"#{r255:02X}{g255:02X}{b255:02X}",
    }


def ps1_synthetic_ab_colours(f_clean: np.ndarray) -> tuple[float, float]:
    w = WAVE_GRID_NM

    def ab_mag(band: str) -> float:
        wx, tx = _PS1_CURVES_NM[band]
        t = np.interp(w, wx, tx, left=0.0, right=0.0)
        num = float(np.trapezoid(f_clean * t * w, w))
        den = float(np.trapezoid(t / w, w))
        return -2.5 * np.log10(max(num / max(den, 1e-30), 1e-30))

    g_mag, r_mag, i_mag = ab_mag("g"), ab_mag("r"), ab_mag("i")
    return g_mag - r_mag, r_mag - i_mag
