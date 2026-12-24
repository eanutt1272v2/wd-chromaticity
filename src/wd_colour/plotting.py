from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import shutil

import matplotlib

matplotlib.use("Agg")
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .colorimetry import (
    BB_TEMPS,
    BB_U,
    BB_V,
    BB_XY,
    CMF_XYZ,
    M_XYZ_TO_SRGB,
    WAVE_GRID_NM,
    srgb_oetf,
)

_M_SRGB_TO_XYZ: NDArray[np.float64] = np.linalg.inv(M_XYZ_TO_SRGB)

_CLARET_PROFILES: dict[str, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = {
    "DZ": (
        np.array([0.46, 0.24, -0.10, 0.04]),
        np.array([0.56, 0.22, -0.06, 0.03]),
        np.array([0.74, 0.16, 0.02, 0.02]),
    ),
    "DQ": (
        np.array([0.48, 0.22, -0.08, 0.04]),
        np.array([0.62, 0.18, -0.04, 0.03]),
        np.array([0.76, 0.14, 0.02, 0.02]),
    ),
    "DA": (
        np.array([0.42, 0.18, -0.06, 0.02]),
        np.array([0.50, 0.16, -0.04, 0.02]),
        np.array([0.60, 0.14, -0.02, 0.02]),
    ),
}


@dataclass(frozen=True)
class DiscLayout:
    row_h: float = 2.45
    row_gap: float = 0.56
    left_w: float = 4.95
    col_gap: float = 0.24
    sub_h: float = 0.96
    mid_gap: float = 0.44
    sub_gap: float = 0.50
    pad_l: float = 0.56
    pad_r: float = 0.14
    pad_b: float = 0.38
    pad_t: float = 0.14


def short_wd_label(wdj: str) -> str:
    m = re.match(r"^WD\s*J?(\d{4})\d*(?:\.\d+)?([+-\u2212])(\d{4})", str(wdj).strip())
    if m:
        sign = "+" if m.group(2) == "+" else "\u2212"
        return f"WD J{m.group(1)}{sign}{m.group(3)}"
    return str(wdj).strip()


def apply_style() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    has_tex = shutil.which("latex") is not None
    plt.rcParams.update(
        {
            "text.usetex": has_tex,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#000000",
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.minor.width": 0.40,
            "ytick.minor.width": 0.40,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "legend.fancybox": False,
            "legend.framealpha": 1.0,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#000000",
            "patch.linewidth": 0.55,
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
        }
    )


def _claret_eval(mu: NDArray[np.float64], coeffs: NDArray[np.float64], clamp: bool = True) -> NDArray[np.float64]:
    """Claret four-term limb-darkening law (Eq. 9 of Hollands et al. 2026) in float64."""
    mu_c = np.clip(np.asarray(mu, dtype=np.float64), 0.0, 1.0)
    terms = sum(
        float(coeffs[k - 1]) * (1.0 - np.power(mu_c, 0.5 * k)) for k in range(1, 5)
    )
    val = 1.0 - terms
    return np.clip(val, 0.0, 1.0) if clamp else np.maximum(val, 1e-9)


def claret_rgb_at_mu(
    mu: NDArray[np.float64], lin_rgb: Any, spec_type: str = "DZ", clamp: bool = True
) -> NDArray[np.float64]:
    upper = str(spec_type).upper()
    key = "DQ" if upper.startswith("DQ") else ("DZ" if upper.startswith("DZ") else "DA")
    c_r, c_g, c_b = _CLARET_PROFILES[key]
    base = np.clip(np.asarray(lin_rgb, dtype=np.float64), 0.0, 1.0)
    base = base / max(float(base.max()), 1e-12)
    channels = np.stack(
        [
            base[0] * _claret_eval(mu, c_r, clamp=clamp),
            base[1] * _claret_eval(mu, c_g, clamp=clamp),
            base[2] * _claret_eval(mu, c_b, clamp=clamp),
        ],
        axis=-1,
    )
    return np.clip(channels, 0.0, 1.0) if clamp else channels


def make_stellar_disc(
    lin_rgb: Any, spec_type: str = "DZ", size: int = 512, supersample: int = 2
) -> NDArray[np.float64]:
    n = size * supersample
    span = 1.18
    coords = np.linspace(-span, span, n)
    xx, yy = np.meshgrid(coords, coords)
    r2 = xx**2 + yy**2
    inside = r2 <= 1.0
    mu = np.zeros_like(r2)
    mu[inside] = np.sqrt(1.0 - r2[inside])

    img_lin = np.zeros((n, n, 3), dtype=np.float64)
    img_lin[inside] = claret_rgb_at_mu(mu[inside], lin_rgb, spec_type=spec_type)
    img_srgb = srgb_oetf(img_lin)

    if supersample > 1:
        img_srgb = img_srgb.reshape(size, supersample, size, supersample, 3).mean(
            axis=(1, 3)
        )
    return np.clip(img_srgb, 0.0, 1.0)


def _cie_background(
    x_min: float, x_max: float, y_min: float, y_max: float, n: int = 480
) -> NDArray[np.float64]:
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, n), np.linspace(y_min, y_max, n))
    xyz = np.stack([xx, yy, np.maximum(1.0 - xx - yy, 0.0)], axis=-1)
    lin = np.clip(np.einsum("ij,...j->...i", M_XYZ_TO_SRGB, xyz), 0.0, None)
    peak: NDArray[np.float64] = np.max(lin, axis=-1, keepdims=True)
    disp: NDArray[np.float64] = srgb_oetf(np.divide(lin, peak, out=np.zeros_like(lin), where=peak > 0))
    sl_xy = CMF_XYZ[:, :2] / CMF_XYZ.sum(axis=1, keepdims=True)
    inside = (
        MplPath(sl_xy)
        .contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
        .reshape(xx.shape)
    )
    disp[~inside] = 1.0
    return disp


def _uv_to_xy(
    u_val: NDArray[np.float64], v_val: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    denom = 2.0 * u_val - 8.0 * v_val + 4.0
    return (3.0 * u_val) / denom, (2.0 * v_val) / denom


def plot_cie_diagram(
    results_df: pd.DataFrame,
    out_path: Path,
    bounds: tuple[float, float, float, float] = (0.20, 0.55, 0.18, 0.52),
    label_ids: Iterable[str] = (),
    label_offsets: dict[str, tuple[float, float, str]] | None = None,
    benchmark_ids: Iterable[str] = (),
) -> None:
    apply_style()
    x_min, x_max, y_min, y_max = bounds
    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=300)
    ax.imshow(
        _cie_background(x_min, x_max, y_min, y_max, n=480),
        origin="lower",
        extent=(x_min, x_max, y_min, y_max),
        aspect="auto",
        zorder=0,
    )

    sl_xy = CMF_XYZ[:, :2] / CMF_XYZ.sum(axis=1, keepdims=True)
    ax.plot(
        np.append(sl_xy[:, 0], sl_xy[0, 0]),
        np.append(sl_xy[:, 1], sl_xy[0, 1]),
        color="#000000",
        lw=1.35,
        zorder=2,
    )

    primaries = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.64, 0.33]])
    ax.plot(
        primaries[:, 0], primaries[:, 1], ls=":", color="#000000", lw=0.85, zorder=3
    )
    ax.scatter(
        primaries[:3, 0],
        primaries[:3, 1],
        marker="s",
        s=18,
        facecolors="#FFFFFF",
        edgecolors="#000000",
        linewidths=0.65,
        zorder=4,
    )

    ax.plot(BB_XY[:, 0], BB_XY[:, 1], color="#000000", lw=0.95, zorder=3)
    du_bb = np.gradient(BB_U)
    dv_bb = np.gradient(BB_V)
    n_bb = np.maximum(np.hypot(du_bb, dv_bb), 1e-12)
    nu_bb, nv_bb = -dv_bb / n_bb, du_bb / n_bb
    for sign in (-1.0, 1.0):
        rx, ry = _uv_to_xy(BB_U + sign * 0.01 * nu_bb, BB_V + sign * 0.01 * nv_bb)
        ax.plot(rx, ry, ls="--", color="#3A3A3A", lw=0.55, zorder=3)

    ax.scatter([BB_XY[-1, 0]], [BB_XY[-1, 1]], color="#000000", s=14, zorder=4)
    for temp_k in range(2000, 10001, 1000):
        idx_t = int(np.argmin(np.abs(BB_TEMPS - temp_k)))
        u0, v0 = BB_U[idx_t], BB_V[idx_t]
        i1, i2 = max(idx_t - 2, 0), min(idx_t + 2, len(BB_TEMPS) - 1)
        du_t, dv_t = BB_U[i2] - BB_U[i1], BB_V[i2] - BB_V[i1]
        norm = float(np.hypot(du_t, dv_t))
        if norm == 0.0:
            continue
        nu, nv = -dv_t / norm, du_t / norm
        half = 0.0065 if temp_k in (2000, 5000, 10000) else 0.0030
        x_seg, y_seg = _uv_to_xy(
            np.array([u0 - half * nu, u0 + half * nu]),
            np.array([v0 - half * nv, v0 + half * nv]),
        )
        ax.plot(x_seg, y_seg, color="#000000", lw=0.75, zorder=3)
        if temp_k in (2000, 5000, 10000):
            pad_xy = {2000: 0.000, 5000: -0.002, 10000: -0.002}[temp_k]
            dx_off = {2000: -0.013, 5000: -0.005, 10000: -0.006}[temp_k]
            ax.text(
                x_seg[0] + dx_off,
                y_seg[0] + pad_xy,
                (
                    rf"{temp_k // 1000}$\,\mathrm{{kK}}$"
                    if temp_k == 2000
                    else f"{temp_k // 1000}"
                ),
                fontsize=9.5,
                ha="center",
                va="bottom",
                zorder=4,
            )

    bench_set = set(benchmark_ids)
    is_bench = results_df["star_id"].isin(bench_set)
    cand_df = results_df[~is_bench]
    bench_df = results_df[is_bench]

    dot_s = 5.5
    dot_lw = 0.30
    radius_pt = 0.5 * (dot_s**0.5) + 0.5 * dot_lw

    ax.scatter(
        cand_df["x"],
        cand_df["y"],
        c=cand_df["hex"],
        marker="o",
        s=dot_s,
        edgecolors="#000000",
        linewidths=dot_lw,
        alpha=1.0,
        zorder=5,
    )
    if not bench_df.empty:
        ax.scatter(
            bench_df["x"],
            bench_df["y"],
            c=bench_df["hex"],
            marker="s",
            s=dot_s + 2.0,
            edgecolors="#000000",
            linewidths=0.35,
            alpha=1.0,
            zorder=6,
        )

    offsets = label_offsets or {}
    bench_s = dot_s + 2.0
    bench_lw = 0.35
    bench_half_pt = 0.5 * (bench_s**0.5) + 0.5 * bench_lw

    x_span, y_span = x_max - x_min, y_max - y_min
    placed_boxes: list[tuple[float, float, float, float]] = [
        (x_min, x_min + 0.44 * x_span, y_max - 0.24 * y_span, y_max),
    ]
    box_w, box_h = 0.195 * x_span, 0.040 * y_span
    pt_to_dx = x_span / (5.6 * 72.0)
    pt_to_dy = y_span / (5.2 * 72.0)

    candidate_offsets: list[tuple[float, float, str]] = [
        (-16.0, 14.0, "right"),
        (16.0, 14.0, "left"),
        (-18.0, -14.0, "right"),
        (18.0, -14.0, "left"),
        (-24.0, 4.0, "right"),
        (24.0, 4.0, "left"),
        (-14.0, 26.0, "right"),
        (14.0, 26.0, "left"),
        (-14.0, -26.0, "right"),
        (14.0, -26.0, "left"),
        (-30.0, -22.0, "right"),
        (30.0, -22.0, "left"),
    ]

    def _box_for(
        px: float, py: float, dx: float, dy: float, ha: str
    ) -> tuple[float, float, float, float]:
        cx = px + dx * pt_to_dx
        cy = py + dy * pt_to_dy
        if ha == "right":
            return (cx - box_w, cx, cy - 0.5 * box_h, cy + 0.5 * box_h)
        return (cx, cx + box_w, cy - 0.5 * box_h, cy + 0.5 * box_h)

    def _overlap_score(
        box: tuple[float, float, float, float], px: float, py: float
    ) -> float:
        x0, x1, y0, y1 = box
        score = 0.0
        if x0 < x_min + 0.01 * x_span or x1 > x_max - 0.01 * x_span:
            score += 50.0
        if y0 < y_min + 0.01 * y_span or y1 > y_max - 0.01 * y_span:
            score += 50.0
        pad_x, pad_y = 0.012 * x_span, 0.006 * y_span
        for bx0, bx1, by0, by1 in placed_boxes:
            ox = max(0.0, min(x1 + pad_x, bx1 + pad_x) - max(x0 - pad_x, bx0 - pad_x))
            oy = max(0.0, min(y1 + pad_y, by1 + pad_y) - max(y0 - pad_y, by0 - pad_y))
            if ox > 0.0 and oy > 0.0:
                score += 100.0 * (ox / box_w) * (oy / box_h) + 5.0
        idx_bb = int(np.argmin(np.hypot(BB_XY[:, 0] - px, BB_XY[:, 1] - py)))
        away_x = px - BB_XY[idx_bb, 0]
        away_y = py - BB_XY[idx_bb, 1]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if (cx - px) * away_x + (cy - py) * away_y < 0:
            score += 0.5
        return score

    for sid in label_ids:
        sub = results_df[results_df["star_id"] == sid]
        if sub.empty:
            continue
        r = sub.iloc[0]
        px, py = float(r["x"]), float(r["y"])
        if sid in offsets:
            dx, dy, ha = offsets[sid]
        else:
            dx, dy, ha = min(
                candidate_offsets,
                key=lambda cand: _overlap_score(_box_for(px, py, *cand), px, py),
            )
        placed_boxes.append(_box_for(px, py, dx, dy, ha))

        ray_norm = max((dx * dx + dy * dy) ** 0.5, 1e-9)
        ux, uy = abs(dx) / ray_norm, abs(dy) / ray_norm
        shrink_b = bench_half_pt / max(ux, uy, 1e-9) if sid in bench_set else radius_pt
        ax.annotate(
            short_wd_label(sid),
            (px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10.5,
            ha=ha,
            va="center",
            arrowprops=dict(
                arrowstyle="-",
                color="#000000",
                lw=0.45,
                shrinkA=0,
                shrinkB=shrink_b,
                relpos=(0.5, 0.5),
            ),
            bbox=dict(
                boxstyle="square,pad=0.15",
                facecolor="#FFFFFF",
                edgecolor="#000000",
                linewidth=0.45,
                alpha=1.0,
            ),
            zorder=7,
        )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#FFFFFF",
            markeredgecolor="#000000",
            markeredgewidth=0.5,
            markersize=4.2,
            label="DESI DR1 sample",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="#FFFFFF",
            markeredgecolor="#000000",
            markeredgewidth=0.55,
            markersize=4.2,
            label="Hollands et al. (2026) reference",
        ),
        Line2D(
            [0],
            [0],
            color="#000000",
            lw=0.95,
            label=r"Blackbody locus ($\mathrm{kK}$ ticks)",
        ),
        Line2D(
            [0],
            [0],
            color="#3A3A3A",
            lw=0.55,
            ls="--",
            label=r"$|d_{uv}| = 0.01$ outlier threshold",
        ),
        Line2D([0], [0], color="#000000", lw=0.85, ls=":", label="sRGB gamut boundary"),
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=8.6,
        handlelength=1.6,
        labelspacing=0.32,
        borderpad=0.38,
    )
    frame = leg.get_frame()
    frame.set_linewidth(0.5)
    frame.set_edgecolor("#000000")
    frame.set_facecolor("#FFFFFF")
    frame.set_alpha(1.0)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.tick_params(labelsize=11.0)
    ax.set_xlabel(r"CIE $x$", fontsize=13.5)
    ax.set_ylabel(r"CIE $y$", fontsize=13.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_disc_visualisations(
    records: list[dict[str, Any]], out_path: Path, layout: DiscLayout = DiscLayout()
) -> None:
    apply_style()
    vis = (WAVE_GRID_NM >= 370.0) & (WAVE_GRID_NM <= 740.0)
    w_vis = WAVE_GRID_NM[vis]
    n = len(records)

    disc_s = layout.row_h
    fig_w = layout.pad_l + layout.left_w + layout.col_gap + disc_s + layout.pad_r
    fig_h = (
        layout.pad_b + n * layout.row_h + max(n - 1, 0) * layout.row_gap + layout.pad_t
    )
    fig: Figure = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    mu_grid = np.linspace(0.0, 1.0, 200)
    mu_pts = np.linspace(0.05, 1.0, 9)
    r_grid = np.linspace(-1.0, 1.0, 400)
    mu_of_r = np.sqrt(np.clip(1.0 - r_grid**2, 0.0, 1.0))

    for i, rec in enumerate(records):
        y0_in = layout.pad_b + (n - 1 - i) * (layout.row_h + layout.row_gap)
        x_left = layout.pad_l / fig_w
        w_left = layout.left_w / fig_w
        spec_h = layout.row_h - layout.sub_h - layout.mid_gap

        col = rec["col"]
        lin_rgb = [col["R_lin"], col["G_lin"], col["B_lin"]]
        spt = rec["spt"]
        short_id = short_wd_label(rec["wdj"])

        ax_s: Axes = fig.add_axes(
            (
                x_left,
                (y0_in + layout.sub_h + layout.mid_gap) / fig_h,
                w_left,
                spec_h / fig_h,
            )
        )
        scale = max(float(np.percentile(rec["f_smooth"][vis], 99.5)), 1e-30)
        y_sm = np.clip(rec["f_smooth"][vis] / scale, 0.0, 1.05)
        y_raw = np.clip(rec["f_sky"][vis] / scale, 0.0, 1.05)
        ax_s.fill_between(w_vis, 0.0, y_sm, color=col["hex"], alpha=1.0, zorder=1)
        ax_s.plot(w_vis, y_raw, color="#7A7A7A", lw=0.32, alpha=1.0, zorder=2)
        ax_s.plot(w_vis, y_sm, color="#000000", lw=0.75, alpha=1.0, zorder=3)
        ax_s.text(
            0.985,
            0.89,
            f"{spt} ({short_id})  {col['hex']}",
            transform=ax_s.transAxes,
            ha="right",
            va="top",
            fontsize=9.8,
            bbox=dict(
                boxstyle="square,pad=0.16",
                facecolor="#FFFFFF",
                edgecolor="#000000",
                linewidth=0.45,
                alpha=1.0,
            ),
            zorder=4,
        )
        ax_s.set_xlim(370.0, 740.0)
        ax_s.set_ylim(0.0, 1.12)
        ax_s.set_yticks([0.0, 0.5, 1.0])
        ax_s.set_ylabel(r"Normalised $F_{\lambda}$", fontsize=10.2)
        ax_s.set_xlabel(r"Wavelength ($\mathrm{nm}$)", fontsize=9.8, labelpad=2)
        ax_s.tick_params(labelsize=9.2)

        sub_w = (layout.left_w - 2.0 * layout.sub_gap) / 3.0
        y_sub = y0_in / fig_h
        h_sub = layout.sub_h / fig_h

        ax_mu: Axes = fig.add_axes((x_left, y_sub, sub_w / fig_w, h_sub))
        rgb_mu = claret_rgb_at_mu(mu_grid, lin_rgb, spec_type=spt)
        rgb_pts = claret_rgb_at_mu(mu_pts, lin_rgb, spec_type=spt)
        for ch, c_hex in enumerate(("#D62728", "#2CA02C", "#1F77B4")):
            ax_mu.plot(mu_grid, rgb_mu[:, ch], color=c_hex, lw=0.75)
            ax_mu.scatter(mu_pts, rgb_pts[:, ch], color="#000000", s=2.0, zorder=4)
        ax_mu.set_xlim(0.0, 1.0)
        ax_mu.set_ylim(0.0, 1.05)
        ax_mu.set_xticks([0.0, 0.5, 1.0])
        ax_mu.set_yticks([0.0, 0.5, 1.0])
        ax_mu.set_xlabel(r"$\mu$", fontsize=9.6, labelpad=2)
        ax_mu.set_ylabel(r"Linear $R/G/B$", fontsize=9.6, labelpad=2)
        ax_mu.tick_params(labelsize=9.0)

        ax_r: Axes = fig.add_axes(
            (
                (layout.pad_l + sub_w + layout.sub_gap) / fig_w,
                y_sub,
                sub_w / fig_w,
                h_sub,
            )
        )
        rgb_r = claret_rgb_at_mu(mu_of_r, lin_rgb, spec_type=spt)
        for ch, c_hex in enumerate(("#D62728", "#2CA02C", "#1F77B4")):
            ax_r.plot(r_grid, rgb_r[:, ch], color=c_hex, lw=0.75)
        ax_r.axvline(-1.0, color="#000000", ls=":", lw=0.55)
        ax_r.axvline(1.0, color="#000000", ls=":", lw=0.55)
        ax_r.set_xlim(-1.12, 1.12)
        ax_r.set_ylim(0.0, 1.05)
        ax_r.set_xticks([-1, 0, 1])
        ax_r.set_yticks([0.0, 0.5, 1.0])
        ax_r.set_xlabel(r"$r$", fontsize=9.6, labelpad=2)
        ax_r.set_ylabel(r"Linear $R/G/B$", fontsize=9.6, labelpad=2)
        ax_r.tick_params(labelsize=9.0)

        ax_xy: Axes = fig.add_axes(
            (
                (layout.pad_l + 2.0 * (sub_w + layout.sub_gap)) / fig_w,
                y_sub,
                sub_w / fig_w,
                h_sub,
            )
        )
        valid_r = np.abs(r_grid) <= 0.99
        rgb_r_raw = claret_rgb_at_mu(
            mu_of_r[valid_r], lin_rgb, spec_type=spt, clamp=False
        )
        xyz_r = rgb_r_raw @ _M_SRGB_TO_XYZ.T
        s_xyz = np.maximum(xyz_r.sum(axis=-1), 1e-15)
        ax_xy.plot(
            r_grid[valid_r], xyz_r[:, 0] / s_xyz, color="#D62728", lw=0.75, label=r"$x$"
        )
        ax_xy.plot(
            r_grid[valid_r], xyz_r[:, 1] / s_xyz, color="#2CA02C", lw=0.75, label=r"$y$"
        )
        leg_xy = ax_xy.legend(
            loc="lower center",
            ncol=2,
            fontsize=8.4,
            handlelength=1.1,
            columnspacing=0.8,
            borderpad=0.22,
        )
        leg_xy.get_frame().set_linewidth(0.45)
        ax_xy.axvline(-1.0, color="#000000", ls=":", lw=0.55)
        ax_xy.axvline(1.0, color="#000000", ls=":", lw=0.55)
        ax_xy.set_xlim(-1.12, 1.12)
        ax_xy.set_ylim(0.15, 0.58)
        ax_xy.set_xticks([-1, 0, 1])
        ax_xy.set_yticks([0.2, 0.3, 0.4, 0.5])
        ax_xy.set_xlabel(r"$r$", fontsize=9.6, labelpad=2)
        ax_xy.set_ylabel(r"Chromaticity $(x, y)$", fontsize=9.6, labelpad=2)
        ax_xy.tick_params(labelsize=9.0)

        ax_d: Axes = fig.add_axes(
            (
                (layout.pad_l + layout.left_w + layout.col_gap) / fig_w,
                y0_in / fig_h,
                disc_s / fig_w,
                layout.row_h / fig_h,
            )
        )
        ax_d.set_facecolor("#000000")
        ax_d.imshow(make_stellar_disc(lin_rgb, spec_type=spt, size=512, supersample=2))
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        ax_d.tick_params(which="both", bottom=False, top=False, left=False, right=False)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
