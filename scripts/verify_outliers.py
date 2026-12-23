from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from wd_colour import DEFAULT_CACHE_DIR, DEFAULT_CATALOGUE_PATH, DEFAULT_OUTPUT_DIR
from wd_colour.colourimetry import (
    clean_spectrum,
    log,
    ps1_synthetic_ab_colours,
    spectrum_to_colour,
    wdj_to_stem,
)
from wd_colour.desi import load_catalogue
from wd_colour.verifying import (
    dichroic_overlap_zscore,
    estimate_distance_and_ebv,
    query_gaia_dr3,
    query_literature,
    query_ps1,
)


@dataclass(frozen=True)
class VettingThresholds:
    min_duv: float = 0.01
    max_ruwe: float = 1.4
    max_pm_sep_arcsec: float = 0.5
    max_overlap_sigma: float = 3.0
    max_dq_overlap_sigma: float = 3.5
    max_colour_diff_mag: float = 0.15


def _as_float(value: object) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def apply_verifying_flags(
    df: pd.DataFrame, thresholds: VettingThresholds
) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        return out

    if "delta_g_r" not in out.columns and {"ps1_synth_g_r", "ps1_g_r"}.issubset(
        out.columns
    ):
        out["delta_g_r"] = out["ps1_synth_g_r"] - out["ps1_g_r"]
    if "delta_r_i" not in out.columns and {"ps1_synth_r_i", "ps1_r_i"}.issubset(
        out.columns
    ):
        out["delta_r_i"] = out["ps1_synth_r_i"] - out["ps1_r_i"]

    is_dq = out["specType"].astype(str).str.upper().str.startswith("DQ")
    overlap_limit = np.where(
        is_dq, thresholds.max_dq_overlap_sigma, thresholds.max_overlap_sigma
    )

    out["pass_duv"] = out["duv_sky"].notna() & (
        out["duv_sky"].abs() > thresholds.min_duv
    )
    out["pass_ruwe"] = out["ruwe"].notna() & (out["ruwe"] < thresholds.max_ruwe)
    out["pass_pm"] = out["pm_sep_arcsec"].notna() & (
        out["pm_sep_arcsec"] < thresholds.max_pm_sep_arcsec
    )
    out["pass_overlap"] = out["overlap_sigma"].notna() & (
        out["overlap_sigma"].abs() < overlap_limit
    )
    out["pass_g_r"] = (
        out["delta_g_r"].notna()
        & (out["delta_g_r"].abs() <= thresholds.max_colour_diff_mag)
        if "delta_g_r" in out.columns
        else True
    )
    out["pass_r_i"] = (
        out["delta_r_i"].notna()
        & (out["delta_r_i"].abs() <= thresholds.max_colour_diff_mag)
        if "delta_r_i" in out.columns
        else True
    )
    out["passed"] = (
        out["pass_duv"]
        & out["pass_ruwe"]
        & out["pass_pm"]
        & out["pass_overlap"]
        & out["pass_g_r"]
        & out["pass_r_i"]
    )
    return out


def _split_output_paths(all_csv: Path) -> tuple[Path, Path]:
    prefix = all_csv.stem.removesuffix("_verification_all")
    return (
        all_csv.with_name(f"{prefix}_verification_passed.csv"),
        all_csv.with_name(f"{prefix}_verification_failed.csv"),
    )


def _write_outputs(df: pd.DataFrame, all_csv: Path, action: str) -> None:
    all_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(all_csv, index=False)
    if "passed" not in df.columns:
        log("verifying", f"{action} {len(df)} offline rows -> {all_csv}")
        return

    passed_csv, failed_csv = _split_output_paths(all_csv)
    passed_df = df[df["passed"]]
    failed_df = df[~df["passed"]]
    passed_df.to_csv(passed_csv, index=False)
    failed_df.to_csv(failed_csv, index=False)
    log(
        "verifying",
        f"{action} {len(df)} total -> {all_csv} | "
        f"{len(passed_df)} passed -> {passed_csv} | "
        f"{len(failed_df)} failed -> {failed_csv}",
    )


def _inspect_target(
    wdj_name: str,
    cat_row: pd.Series,
    spectra_dir: Path,
    session: requests.Session,
    offline: bool,
    max_retries: int = 4,
) -> tuple[dict | None, requests.Session]:
    npz_path = spectra_dir / f"{wdj_to_stem(wdj_name)}.npz"
    if not npz_path.exists():
        log("verifying", f"{wdj_name}: skipped (missing cached spectrum)", level="WARN")
        return None, session

    with np.load(npz_path) as data:
        flux_sky, status = clean_spectrum(
            data["w_nm"], data["flux"], ivar=data["ivar"], mask_sky=True
        )
    if status != "ok":
        log("verifying", f"{wdj_name}: skipped ({status})", level="WARN")
        return None, session

    colour_metrics = spectrum_to_colour(flux_sky)
    if colour_metrics is None:
        log("verifying", f"{wdj_name}: skipped (non_positive_flux)", level="WARN")
        return None, session

    ps1_synth_gr, ps1_synth_ri = ps1_synthetic_ab_colours(flux_sky)
    duv_sky = _as_float(colour_metrics["duv_signed"])
    spec_type = str(cat_row["specType"])
    ra_deg = _as_float(cat_row["ra_deg"])
    dec_deg = _as_float(cat_row["dec_deg"])

    row: dict[str, object] = {
        "star_id": wdj_name,
        "specType": spec_type,
        "TEFF": _as_float(cat_row["TEFF"]),
        "duv_sky": duv_sky,
        "green_excess": _as_float(colour_metrics["green_excess"]),
        "hex": colour_metrics["hex"],
        "ps1_synth_g_r": _as_float(ps1_synth_gr),
        "ps1_synth_r_i": _as_float(ps1_synth_ri),
    }
    if offline:
        return row, session

    gaia_row: dict | None = None
    ps1_row: dict | None = None
    for attempt in range(1, max_retries + 1):
        had_gaia = gaia_row is not None
        if gaia_row is None:
            gaia_row = query_gaia_dr3(session, ra_deg, dec_deg)
        if ps1_row is None or (not had_gaia and gaia_row is not None):
            ps1_row = query_ps1(session, ra_deg, dec_deg, gaia_row)
        if gaia_row is not None and ps1_row is not None:
            break
        if attempt < max_retries:
            missing = [
                name
                for name, val in (("Gaia DR3", gaia_row), ("Pan-STARRS1", ps1_row))
                if val is None
            ]
            log(
                "verifying",
                f"{wdj_name}: {', '.join(missing)} returned no response "
                f"(attempt {attempt}/{max_retries}); resetting session and retrying",
                level="WARN",
            )
            session.close()
            session = requests.Session()
            time.sleep(2.5 * attempt)

    gaia_id = (
        int(gaia_row["source_id"])
        if gaia_row and gaia_row.get("source_id") is not None
        else None
    )
    parallax_mas = _as_float(gaia_row.get("parallax") if gaia_row else None)
    dist_pc, ebv_approx = estimate_distance_and_ebv(ra_deg, dec_deg, parallax_mas)

    ps1_gr = _as_float(ps1_row.get("ps1_g_minus_r") if ps1_row else None)
    ps1_ri = _as_float(ps1_row.get("ps1_r_minus_i") if ps1_row else None)

    lit_ra = _as_float(gaia_row.get("ra")) if gaia_row else ra_deg
    lit_dec = _as_float(gaia_row.get("dec")) if gaia_row else dec_deg
    vizier_hits = query_literature(session, lit_ra, lit_dec, gaia_id)
    ov_sigma = _as_float(dichroic_overlap_zscore(session, ra_deg, dec_deg))

    row.update(
        {
            "gaia_id": str(gaia_id) if gaia_id is not None else "",
            "dist_pc": dist_pc,
            "distant_gt_100pc": bool(np.isfinite(dist_pc) and dist_pc > 100.0),
            "gal_ebv_approx": ebv_approx,
            "ruwe": _as_float(gaia_row.get("ruwe") if gaia_row else None),
            "pm_sep_arcsec": _as_float(
                ps1_row.get("pm_sep_arcsec") if ps1_row else None
            ),
            "ps1_g_r": ps1_gr,
            "ps1_r_i": ps1_ri,
            "delta_g_r": float(row["ps1_synth_g_r"]) - ps1_gr,
            "delta_r_i": float(row["ps1_synth_r_i"]) - ps1_ri,
            "overlap_sigma": ov_sigma,
            "vizier": vizier_hits,
        }
    )
    return row, session


def parse_args() -> argparse.Namespace:
    run_tag = DEFAULT_OUTPUT_DIR.name
    tables_dir = DEFAULT_OUTPUT_DIR / "tables"
    parser = argparse.ArgumentParser(
        description=(
            "Verify DESI DR1 chromaticity outliers against Gaia DR3, Pan-STARRS1 DR2, "
            "VizieR white-dwarf catalogues, Galactic dust slab extinction, and DESI B-R arm overlap."
        )
    )
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--outliers-csv", type=Path, default=tables_dir / f"{run_tag}_outliers.csv"
    )
    parser.add_argument(
        "--out-csv", type=Path, default=tables_dir / f"{run_tag}_verification_all.csv"
    )
    parser.add_argument("--stars", nargs="*", default=[])
    parser.add_argument("--max-ruwe", type=float, default=1.4)
    parser.add_argument("--max-pm-sep", type=float, default=0.5)
    parser.add_argument("--max-overlap-sigma", type=float, default=3.0)
    parser.add_argument("--max-dq-overlap-sigma", type=float, default=3.5)
    parser.add_argument("--max-colour-diff", type=float, default=0.15)
    parser.add_argument("--max-target-retries", type=int, default=4)
    parser.add_argument(
        "--recompute-flags",
        action="store_true",
        help="Re-evaluate boolean pass/fail flags on existing --out-csv without network calls.",
    )
    parser.add_argument(
        "--retry-missing",
        action="store_true",
        help="Re-query only rows with NaN RUWE or PM separation in existing --out-csv.",
    )
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = VettingThresholds(
        max_ruwe=args.max_ruwe,
        max_pm_sep_arcsec=args.max_pm_sep,
        max_overlap_sigma=args.max_overlap_sigma,
        max_dq_overlap_sigma=args.max_dq_overlap_sigma,
        max_colour_diff_mag=args.max_colour_diff,
    )

    if args.retry_missing:
        df = pd.read_csv(args.out_csv, dtype={"gaia_id": "string"})
        df["gaia_id"] = df["gaia_id"].fillna("").astype(object)
        missing_mask = df["ruwe"].isna() | df["pm_sep_arcsec"].isna()
        missing_ids = df.loc[missing_mask, "star_id"].astype(str).tolist()
        if not missing_ids:
            log("verifying", "No rows with missing Gaia/PS1 fields; recomputing flags.")
            _write_outputs(
                apply_verifying_flags(df, thresholds), args.out_csv, action="Updated"
            )
            return
        log(
            "verifying",
            f"Re-querying {len(missing_ids)} incomplete row(s): {missing_ids}",
        )
        catalogue_idx = load_catalogue(args.catalogue).set_index("WDJname")
        session = requests.Session()
        spectra_dir = args.cache_dir / "spectra"
        for idx, wdj_name in enumerate(missing_ids, start=1):
            cat_entry = catalogue_idx.loc[wdj_name]
            cat_row = (
                cat_entry.iloc[0] if isinstance(cat_entry, pd.DataFrame) else cat_entry
            )
            row, session = _inspect_target(
                wdj_name,
                cat_row,
                spectra_dir,
                session,
                offline=False,
                max_retries=args.max_target_retries,
            )
            if row is not None:
                flagged_row = apply_verifying_flags(
                    pd.DataFrame([row]), thresholds
                ).iloc[0]
                for col, val in flagged_row.to_dict().items():
                    df.loc[df["star_id"] == wdj_name, col] = val
                log(
                    "verifying",
                    f"[{idx}/{len(missing_ids)}] Refreshed {wdj_name}: "
                    f"RUWE={flagged_row['ruwe']:.2f} PM={flagged_row['pm_sep_arcsec']:.3f}\"",
                )
        df = apply_verifying_flags(df, thresholds)
        _write_outputs(df, args.out_csv, action="Updated")
        return

    if args.recompute_flags:
        flagged_df = apply_verifying_flags(pd.read_csv(args.out_csv), thresholds)
        _write_outputs(flagged_df, args.out_csv, action="Recomputed flags:")
        return

    catalogue_idx = load_catalogue(args.catalogue).set_index("WDJname")
    targets = (
        args.stars or pd.read_csv(args.outliers_csv)["star_id"].astype(str).tolist()
    )
    total = len(targets)
    log(
        "verifying",
        f"Starting verifying for {total} target(s) (offline={args.offline})",
    )

    session = requests.Session()
    spectra_dir = args.cache_dir / "spectra"
    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    for idx, wdj_name in enumerate(targets, start=1):
        if wdj_name not in catalogue_idx.index:
            log(
                "verifying",
                f"[{idx:>2}/{total}] {wdj_name}: skipped (missing from catalogue)",
                level="WARN",
            )
            continue

        cat_entry = catalogue_idx.loc[wdj_name]
        cat_row = (
            cat_entry.iloc[0] if isinstance(cat_entry, pd.DataFrame) else cat_entry
        )

        t_star = time.perf_counter()
        row, session = _inspect_target(
            wdj_name,
            cat_row,
            spectra_dir,
            session,
            args.offline,
            max_retries=args.max_target_retries,
        )
        if row is None:
            continue

        if not args.offline:
            flagged_row = apply_verifying_flags(pd.DataFrame([row]), thresholds).iloc[0]
            row = flagged_row.to_dict()
            dt = time.perf_counter() - t_star
            eta = ((time.perf_counter() - t_start) / idx) * (total - idx)
            tag = "PASS" if row["passed"] else "FAIL"
            log(
                "verifying",
                f"[{idx:>2}/{total}] {wdj_name} [{row['specType']}] {tag} "
                f"duv={row['duv_sky']:+.4f} d={row['dist_pc']:.0f}pc "
                f"E(B-V)~{row['gal_ebv_approx']:.3f} RUWE={row['ruwe']:.2f} "
                f"PM={row['pm_sep_arcsec']:.3f}\" d(g-r)={row['delta_g_r']:+.3f} "
                f"d(r-i)={row['delta_r_i']:+.3f} ov={row['overlap_sigma']:+.2f}σ "
                f"({dt:.1f}s, ETA {eta:.0f}s)",
            )
        else:
            log(
                "verifying",
                f"[{idx:>2}/{total}] {wdj_name} [{row['specType']}] "
                f"duv={row['duv_sky']:+.4f} {row['hex']}",
            )
        rows.append(row)

    out_df = pd.DataFrame(rows)
    if not args.offline and not out_df.empty:
        out_df = apply_verifying_flags(out_df, thresholds)
    _write_outputs(out_df, args.out_csv, action="Wrote")


if __name__ == "__main__":
    main()
