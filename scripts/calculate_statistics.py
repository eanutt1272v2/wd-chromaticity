from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import fisher_exact

from wd_colour import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    EXCLUDED_CALIBRATION_ARTEFACTS,
)
from wd_colour.colourimetry import (
    WAVE_GRID_NM,
    clean_spectrum,
    spectrum_to_colour,
    wdj_to_stem,
)


def section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def fit_na_id_trough(spectra_dir: Path, wdj_name: str) -> None:
    npz = np.load(spectra_dir / f"{wdj_to_stem(wdj_name)}.npz")
    w_nm, flux, ivar = npz["w_nm"], npz["flux"], npz["ivar"]

    valid = (ivar > 0.0) & (w_nm >= 550.0) & (w_nm <= 630.0)
    in_mask = (w_nm >= 588.2) & (w_nm <= 590.4)
    sel = valid & (~in_mask)
    w_fit, f_fit = w_nm[sel], flux[sel]
    sig_fit = 1.0 / np.sqrt(ivar[sel])

    def model(w, c0, c1, amp, mu, sigma):
        return (c0 + c1 * (w - 589.3)) * (
            1.0 - amp * np.exp(-0.5 * ((w - mu) / sigma) ** 2)
        )

    p0 = [
        np.median(f_fit[(w_fit < 568.0) | (w_fit > 612.0)]),
        0.0,
        0.55,
        589.3,
        9.0,
    ]
    popt, pcov = curve_fit(
        model, w_fit, f_fit, p0=p0, sigma=sig_fit, absolute_sigma=True
    )
    perr = np.sqrt(np.diag(pcov))

    fwhm_nm = 2.35482 * abs(popt[4])
    fwhm_err = 2.35482 * perr[4]
    ew_nm = popt[2] * abs(popt[4]) * np.sqrt(2.0 * np.pi)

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


def latex_row(r: pd.Series) -> str:
    """One row of the Appendix Table 4, with LaTeX escaping applied."""
    wdj = str(r.star_id).replace("WDJ", r"WD\,J").replace("-", "$-$")
    hex_tex = "\\#" + str(r.hex).lstrip("#")
    return (
        rf"  \mbox{{{wdj}}} & {r.specType} & ${r.TEFF:.0f}$ & ${r.dist_pc:.0f}$ & "
        rf"${r.duv:+.4f} \pm {r.sig_tot:.4f}$ & ${r.p_tot:.2f}$ & "
        rf"${r.green_excess:+.4f}$ & \texttt{{{hex_tex}}} & "
        rf"${r.ruwe:.2f}$ & ${r.delta_g_r:+.3f}$ & ${r.delta_r_i:+.3f}$ \\"
    )


def main() -> None:
    args = parse_args()
    run_tag = args.out_dir.name
    tables = args.out_dir / "tables"
    spec_dir = args.cache_dir / "spectra"
    rng = np.random.default_rng(args.seed)

    chrom = pd.read_csv(tables / f"{run_tag}_chromaticities.csv")
    chrom = chrom[~chrom["star_id"].isin(EXCLUDED_CALIBRATION_ARTEFACTS)].copy()
    outliers = pd.read_csv(tables / f"{run_tag}_outliers.csv")
    passed = pd.read_csv(tables / f"{run_tag}_verification_passed.csv")
    failed = pd.read_csv(tables / f"{run_tag}_verification_failed.csv")

    is_dq = chrom["specType"].str.upper().str.startswith("DQ")
    is_dz = chrom["specType"].str.upper().str.startswith("DZ")
    is_dza = chrom["specType"].str.upper() == "DZA"
    cct_valid = chrom["cct_K"].dropna()

    section("Sample and CCT summary")
    print(
        f"Valid spectra: {len(chrom)} (DZ-family: {is_dz.sum()}, "
        f"DQ-family: {is_dq.sum()}, DZA: {is_dza.sum()})"
    )
    print(
        f"In-locus (|d_uv| <= 0.01): {len(cct_valid)}/{len(chrom)} "
        f"({100.0 * len(cct_valid) / len(chrom):.1f}%)"
    )
    print(
        f"Median CCT (in-locus): {cct_valid.median():.0f} K "
        f"(16th-84th pct: {np.percentile(cct_valid, 16):.0f}-"
        f"{np.percentile(cct_valid, 84):.0f} K)"
    )
    print(f"In sRGB gamut: {chrom['in_srgb_gamut'].sum()}/{len(chrom)}")

    dc_chrom_path = args.dc_dir / "tables" / f"{args.dc_dir.name}_chromaticities.csv"
    if dc_chrom_path.exists():
        dc_chrom = pd.read_csv(dc_chrom_path)
        dc_out = int(dc_chrom["is_outlier"].sum())
        _, p_fisher = fisher_exact(
            [
                [len(outliers), len(chrom) - len(outliers)],
                [dc_out, len(dc_chrom) - dc_out],
            ],
            alternative="two-sided",
        )
        print(
            f"Cool DC control: {len(dc_chrom) - dc_out}/{len(dc_chrom)} in-locus | "
            f"Fisher exact p-value: {p_fisher:.3e}"
        )

    section("Tilt and Monte Carlo uncertainties")
    k_tilt = (0.15 / 2.5) * np.log(10.0) / (620.0 - 480.0)
    tilt_factor = np.exp(-k_tilt * (WAVE_GRID_NM - 550.0))

    in_locus = chrom[~chrom["is_outlier"]]
    in_plus, in_minus = set(), set()
    in_shifts = []
    for r in in_locus.itertuples(index=False):
        with np.load(spec_dir / f"{wdj_to_stem(r.star_id)}.npz") as d:
            fc, _ = clean_spectrum(d["w_nm"], d["flux"], ivar=d["ivar"], mask_sky=True)
        base = float(r.duv_signed)
        dp = float(spectrum_to_colour(fc * tilt_factor)["duv_signed"])
        dm = float(spectrum_to_colour(fc / tilt_factor)["duv_signed"])
        in_shifts.append(max(abs(dp - base), abs(dm - base)))
        if abs(dp) > 0.01:
            in_plus.add(r.star_id)
        if abs(dm) > 0.01:
            in_minus.add(r.star_id)

    print(
        f"In-locus (N={len(in_locus)}): median |Delta d_uv|={np.median(in_shifts):.5f}, "
        f"max={np.max(in_shifts):.5f} | crossings: +0.15 -> {len(in_plus)}, "
        f"-0.15 -> {len(in_minus)}, union -> {len(in_plus | in_minus)}"
    )

    drop_plus, drop_minus = [], []
    rows = []
    for r in passed.itertuples(index=False):
        with np.load(spec_dir / f"{wdj_to_stem(r.star_id)}.npz") as d:
            w_nm, flux, ivar = d["w_nm"], d["flux"], d["ivar"]
        fc, _ = clean_spectrum(w_nm, flux, ivar=ivar, mask_sky=True)

        base = float(r.duv_sky)
        sigma_pix = np.where(ivar > 0.0, 1.0 / np.sqrt(np.maximum(ivar, 1e-30)), 0.0)
        mc_duvs = []
        for _ in range(args.mc_trials):
            f_draw = flux + rng.normal(0.0, sigma_pix)
            f_mc, st = clean_spectrum(w_nm, f_draw, ivar=ivar, mask_sky=True)
            if st == "ok" and f_mc is not None:
                col = spectrum_to_colour(f_mc)
                if col is not None:
                    mc_duvs.append(float(col["duv_signed"]))
        mc_arr = np.asarray(mc_duvs)
        sig_mc = float(np.std(mc_arr, ddof=1))

        dp = float(spectrum_to_colour(fc * tilt_factor)["duv_signed"])
        dm = float(spectrum_to_colour(fc / tilt_factor)["duv_signed"])
        sig_tilt = max(abs(dp - base), abs(dm - base))
        sig_tot = float(np.hypot(sig_mc, sig_tilt))

        if abs(dp) <= 0.01:
            drop_plus.append(r.star_id)
        if abs(dm) <= 0.01:
            drop_minus.append(r.star_id)

        p_tot = float(
            np.mean(
                np.abs(mc_arr + rng.uniform(-sig_tilt, sig_tilt, size=len(mc_arr)))
                > 0.01
            )
        )
        rows.append(
            {
                "star_id": r.star_id,
                "specType": r.specType,
                "TEFF": r.TEFF,
                "dist_pc": r.dist_pc,
                "duv": base,
                "sig_mc": sig_mc,
                "sig_tilt": sig_tilt,
                "sig_tot": sig_tot,
                "p_tot": p_tot,
                "green_excess": r.green_excess,
                "hex": r.hex,
                "ruwe": r.ruwe,
                "delta_g_r": r.delta_g_r,
                "delta_r_i": r.delta_r_i,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(tables / f"{run_tag}_duv_uncertainties.csv", index=False)
    print(
        f"Verified outliers (N={len(out_df)}): "
        f"median sig_mc={out_df['sig_mc'].median():.5f}, "
        f"median sig_tot={out_df['sig_tot'].median():.5f} | "
        f"P_tot >= 0.95: {(out_df['p_tot'] >= 0.95).sum()}/{len(out_df)}"
    )
    print(f"Drop <= 0.01 under +0.15 mag ({len(drop_plus)}): {drop_plus}")
    print(f"Drop <= 0.01 under -0.15 mag ({len(drop_minus)}): {drop_minus}")
    print(f"Rejected candidates ({len(failed)}): {failed['star_id'].tolist()}")

    section("Na I D trough fit (unmasked flanks)")
    fit_na_id_trough(spec_dir, "WDJ091336.37+443405.41")

    section("Appendix Table 4 LaTeX rows")
    ordered = out_df.reindex(out_df["duv"].abs().sort_values(ascending=False).index)
    for r in ordered.itertuples(index=False):
        print(latex_row(pd.Series(r._asdict())))


if __name__ == "__main__":
    main()
