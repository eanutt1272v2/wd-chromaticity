from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import fisher_exact

from wd_colour import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    EXCLUDED_CALIBRATION_ARTEFACTS,
)
from wd_colour.colorimetry import (
    WAVE_GRID_NM,
    as_float,
    clean_spectrum,
    spectrum_to_colour,
    wdj_to_stem,
)


def section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def fit_na_id_trough(spectra_dir: Path, wdj_name: str) -> None:
    with np.load(spectra_dir / f"{wdj_to_stem(wdj_name)}.npz") as npz:
        w_nm: NDArray[np.float64] = np.asarray(npz["w_nm"], dtype=np.float64)
        flux: NDArray[np.float64] = np.asarray(npz["flux"], dtype=np.float64)
        ivar: NDArray[np.float64] = np.asarray(npz["ivar"], dtype=np.float64)

    valid = (ivar > 0.0) & (w_nm >= 550.0) & (w_nm <= 630.0)
    in_mask = (w_nm >= 588.2) & (w_nm <= 590.4)
    sel = valid & (~in_mask)
    w_fit: NDArray[np.float64] = w_nm[sel]
    f_fit: NDArray[np.float64] = flux[sel]
    sig_fit: NDArray[np.float64] = 1.0 / np.sqrt(ivar[sel])

    def model(
        w: NDArray[np.float64],
        c0: float,
        c1: float,
        amp: float,
        mu: float,
        sigma: float,
    ) -> NDArray[np.float64]:
        return (c0 + c1 * (w - 589.3)) * (
            1.0 - amp * np.exp(-0.5 * ((w - mu) / sigma) ** 2)
        )

    p0: list[float] = [
        float(np.median(f_fit[(w_fit < 568.0) | (w_fit > 612.0)])),
        0.0,
        0.55,
        589.3,
        9.0,
    ]
    popt_raw, pcov_raw = curve_fit(
        model, w_fit, f_fit, p0=p0, sigma=sig_fit, absolute_sigma=True
    )
    popt: NDArray[np.float64] = np.asarray(popt_raw, dtype=np.float64)
    pcov: NDArray[np.float64] = np.asarray(pcov_raw, dtype=np.float64)
    perr: NDArray[np.float64] = np.sqrt(np.diag(pcov))

    fwhm_nm = float(2.35482 * abs(popt[4]))
    fwhm_err = float(2.35482 * perr[4])
    ew_nm = float(popt[2] * abs(popt[4]) * np.sqrt(2.0 * np.pi))

    print(
        f"{wdj_name} unmasked Na I D Gaussian fit: "
        f"centre = {popt[3]:.2f} +- {perr[3]:.2f} nm, "
        f"depth = {popt[2] * 100:.1f} +- {perr[2] * 100:.1f}%, "
        f"FWHM = {fwhm_nm:.1f} +- {fwhm_err:.1f} nm, EW = {ew_nm:.1f} nm"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute the paper's summary statistics, uncertainties, "
            "and LaTeX table rows."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--dc-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR.parent / "dc_5500K",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--mc-trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def latex_row(r: Mapping[Any, Any]) -> str:
    wdj = str(r["star_id"]).replace("WDJ", r"WD\,J").replace("-", "$-$")
    hex_tex = "\\#" + str(r["hex"]).lstrip("#")
    return (
        rf"  \mbox{{{wdj}}} & {r['specType']} & ${r['TEFF']:.0f}$ & ${r['dist_pc']:.0f}$ & "
        rf"${r.get('duv', 0.0):+.4f} \pm {r['sig_tot']:.4f}$ & ${r['p_tot']:.2f}$ & "
        rf"${r['green_excess']:+.4f}$ & \texttt{{{hex_tex}}} & "
        rf"${r['ruwe']:.2f}$ & ${r['delta_g_r']:+.3f}$ & ${r['delta_r_i']:+.3f}$ \\"
    )


def main() -> None:
    args = parse_args()
    run_tag = args.out_dir.name
    tables = args.out_dir / "tables"
    spec_dir = args.cache_dir / "spectra"
    rng = np.random.default_rng(args.seed)

    chrom = pd.read_csv(tables / f"{run_tag}_chromaticities.csv")
    chrom = chrom.loc[
        ~chrom["star_id"].isin(list(EXCLUDED_CALIBRATION_ARTEFACTS))
    ].copy()
    outliers = pd.read_csv(tables / f"{run_tag}_outliers.csv")
    passed = pd.read_csv(tables / f"{run_tag}_verification_passed.csv")
    failed = pd.read_csv(tables / f"{run_tag}_verification_failed.csv")

    spt_s: pd.Series = chrom["specType"].astype(str)
    is_dq = spt_s.str.upper().str.startswith("DQ")
    is_dz = spt_s.str.upper().str.startswith("DZ")
    is_dza = spt_s.str.upper() == "DZA"
    cct_valid: pd.Series = chrom["cct_K"].dropna()

    section("Sample and CCT summary")
    print(
        f"Valid spectra: {len(chrom)} (DZ-family: {int(is_dz.sum())}, "
        f"DQ-family: {int(is_dq.sum())}, DZA: {int(is_dza.sum())})"
    )
    print(
        f"In-locus (|d_uv| <= 0.01): {len(cct_valid)}/{len(chrom)} "
        f"({100.0 * len(cct_valid) / len(chrom):.1f}%)"
    )
    print(
        f"Median CCT (in-locus): {as_float(cct_valid.median()):.0f} K "
        f"(16th-84th pct: {float(np.percentile(cct_valid, 16)):.0f}-"
        f"{float(np.percentile(cct_valid, 84)):.0f} K)"
    )
    print(f"In sRGB gamut: {int(as_float(chrom['in_srgb_gamut'].sum()))}/{len(chrom)}")

    dc_chrom_path = args.dc_dir / "tables" / f"{args.dc_dir.name}_chromaticities.csv"
    if dc_chrom_path.exists():
        dc_chrom = pd.read_csv(dc_chrom_path)
        dc_out = int(as_float(dc_chrom["is_outlier"].sum()))
        res_raw = fisher_exact(
            [
                [len(outliers), len(chrom) - len(outliers)],
                [dc_out, len(dc_chrom) - dc_out],
            ],
            alternative="two-sided",
        )
        res_ver = fisher_exact(
            [
                [len(passed), len(chrom) - len(passed)],
                [0, len(dc_chrom)],
            ],
            alternative="two-sided",
        )
        print(
            f"Cool DC control: {len(dc_chrom) - dc_out}/{len(dc_chrom)} in-locus | "
            f"Fisher exact p-value: raw={as_float(res_raw.pvalue):.3e}, "
            f"verified={as_float(res_ver.pvalue):.3e}"
        )

    section("Tilt and Monte Carlo uncertainties")
    k_tilt = (0.15 / 2.5) * np.log(10.0) / (620.0 - 480.0)
    tilt_factor: NDArray[np.float64] = np.exp(-k_tilt * (WAVE_GRID_NM - 550.0))

    in_locus = chrom.loc[~chrom["is_outlier"].astype(bool)]
    in_plus: set[str] = set()
    in_minus: set[str] = set()
    in_shifts: list[float] = []
    for _, row in in_locus.iterrows():
        star_id = str(row["star_id"])
        with np.load(spec_dir / f"{wdj_to_stem(star_id)}.npz") as d:
            fc, _ = clean_spectrum(d["w_nm"], d["flux"], ivar=d["ivar"], mask_sky=True)
        assert fc is not None
        col_p = spectrum_to_colour(fc * tilt_factor)
        col_m = spectrum_to_colour(fc / tilt_factor)
        assert col_p is not None and col_m is not None
        base = as_float(row["duv_signed"])
        dp = as_float(col_p["duv_signed"])
        dm = as_float(col_m["duv_signed"])
        in_shifts.append(max(abs(dp - base), abs(dm - base)))
        if abs(dp) > 0.01:
            in_plus.add(star_id)
        if abs(dm) > 0.01:
            in_minus.add(star_id)

    print(
        f"In-locus (N={len(in_locus)}): median |Delta d_uv|={float(np.median(in_shifts)):.5f}, "
        f"max={float(np.max(in_shifts)):.5f} | crossings: +0.15 -> {len(in_plus)}, "
        f"-0.15 -> {len(in_minus)}, union -> {len(in_plus | in_minus)}"
    )

    drop_plus: list[str] = []
    drop_minus: list[str] = []
    rows: list[dict[str, Any]] = []
    for _, row in passed.iterrows():
        star_id = str(row["star_id"])
        with np.load(spec_dir / f"{wdj_to_stem(star_id)}.npz") as d:
            w_nm: NDArray[np.float64] = np.asarray(d["w_nm"], dtype=np.float64)
            flux: NDArray[np.float64] = np.asarray(d["flux"], dtype=np.float64)
            ivar: NDArray[np.float64] = np.asarray(d["ivar"], dtype=np.float64)
        fc, _ = clean_spectrum(w_nm, flux, ivar=ivar, mask_sky=True)
        assert fc is not None

        base = as_float(row["duv_sky"])
        sigma_pix: NDArray[np.float64] = np.where(
            ivar > 0.0, 1.0 / np.sqrt(np.maximum(ivar, 1e-30)), 0.0
        )
        mc_duvs: list[float] = []
        for _ in range(args.mc_trials):
            f_draw = flux + rng.normal(0.0, sigma_pix)
            f_mc, st = clean_spectrum(w_nm, f_draw, ivar=ivar, mask_sky=True)
            if st == "ok" and f_mc is not None:
                col = spectrum_to_colour(f_mc)
                if col is not None:
                    mc_duvs.append(as_float(col["duv_signed"]))
        mc_arr: NDArray[np.float64] = np.asarray(mc_duvs, dtype=np.float64)
        sig_mc = float(np.std(mc_arr, ddof=1))

        col_p = spectrum_to_colour(fc * tilt_factor)
        col_m = spectrum_to_colour(fc / tilt_factor)
        assert col_p is not None and col_m is not None
        dp = as_float(col_p["duv_signed"])
        dm = as_float(col_m["duv_signed"])
        sig_tilt = max(abs(dp - base), abs(dm - base))
        sig_tot = float(np.hypot(sig_mc, sig_tilt))

        if abs(dp) <= 0.01:
            drop_plus.append(star_id)
        if abs(dm) <= 0.01:
            drop_minus.append(star_id)

        p_tot = float(
            np.mean(
                np.abs(mc_arr + rng.uniform(-sig_tilt, sig_tilt, size=len(mc_arr)))
                > 0.01
            )
        )
        rows.append(
            {
                "star_id": star_id,
                "specType": str(row["specType"]),
                "TEFF": as_float(row["TEFF"]),
                "dist_pc": as_float(row["dist_pc"]),
                "duv": base,
                "sig_mc": sig_mc,
                "sig_tilt": sig_tilt,
                "sig_tot": sig_tot,
                "p_tot": p_tot,
                "green_excess": as_float(row["green_excess"]),
                "hex": str(row["hex"]),
                "ruwe": as_float(row["ruwe"]),
                "delta_g_r": as_float(row["delta_g_r"]),
                "delta_r_i": as_float(row["delta_r_i"]),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(tables / f"{run_tag}_duv_uncertainties.csv", index=False)
    print(
        f"Verified outliers (N={len(out_df)}): "
        f"median sig_mc={as_float(out_df['sig_mc'].median()):.5f}, "
        f"median sig_tot={as_float(out_df['sig_tot'].median()):.5f} | "
        f"P_tot >= 0.95: {int(as_float((out_df['p_tot'] >= 0.95).sum()))}/{len(out_df)}"
    )
    for factor, label in ((1.3, "1.3x"), (float(np.sqrt(2.0)), "sqrt(2)x")):
        p_infl = [
            float(
                np.mean(
                    np.abs(
                        rng.normal(r["duv"], factor * r["sig_mc"], size=10000)
                        + rng.uniform(-r["sig_tilt"], r["sig_tilt"], size=10000)
                    )
                    > 0.01
                )
            )
            for r in rows
        ]
        sig_infl: NDArray[np.float64] = np.hypot(
            factor * out_df["sig_mc"].to_numpy(dtype=np.float64),
            out_df["sig_tilt"].to_numpy(dtype=np.float64),
        )
        n_pass = sum(p >= 0.95 for p in p_infl)
        print(
            f"  Covariance inflation {label:<8}: "
            f"median sig_tot={float(np.median(sig_infl)):.4f} | "
            f"P_tot >= 0.95: {n_pass}/{len(out_df)}"
        )

    print(f"Drop <= 0.01 under +0.15 mag ({len(drop_plus)}): {drop_plus}")
    print(f"Drop <= 0.01 under -0.15 mag ({len(drop_minus)}): {drop_minus}")
    print(
        f"Rejected candidates ({len(failed)}): {failed['star_id'].astype(str).tolist()}"
    )

    section("Na I D trough fit (unmasked flanks)")
    fit_na_id_trough(spec_dir, "WDJ091336.37+443405.41")

    section("Appendix Table 4 LaTeX rows")
    ordered = out_df.iloc[np.argsort(-out_df["duv"].abs().to_numpy(dtype=np.float64))]
    for _, r in ordered.iterrows():
        print(latex_row(r.to_dict()))


if __name__ == "__main__":
    main()
