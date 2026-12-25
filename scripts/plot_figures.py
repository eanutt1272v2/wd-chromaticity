from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from wd_colour import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CATALOGUE_PATH,
    DEFAULT_OUTPUT_DIR,
    EXCLUDED_CALIBRATION_ARTEFACTS,
    ROOT_DIR,
)
from wd_colour.colorimetry import clean_spectrum, log, spectrum_to_colour, wdj_to_stem
from wd_colour.desi import load_catalogue
from wd_colour.plotting import plot_cie_diagram, plot_disc_visualisations

CALLOUT_OFFSETS_PT: dict[str, tuple[float, float, str]] = {
    "WDJ091336.37+443405.41": (-14.0, 14.0, "right"),
    "WDJ042944.71-035422.00": (-18.0, 8.0, "right"),
    "WDJ223250.55+035845.32": (16.0, -14.0, "left"),
    "WDJ151417.00+142354.21": (-12.0, -24.0, "right"),
    "WDJ223224.01-074434.26": (0.0, -30.0, "left"),
    "WDJ101141.58+284559.07": (16.0, -24.0, "center"),
    "WDJ073635.21+411828.68": (12.0, 20.0, "left"),
    "WDJ221414.67+092325.32": (14.0, -12.0, "left"),
    "WDJ100055.37+690330.42": (14.0, -14.0, "left"),
}
DEFAULT_CALLOUT_IDS: tuple[str, ...] = (
    "WDJ223250.55+035845.32",
    "WDJ151417.00+142354.21",
    "WDJ223224.01-074434.26",
    "WDJ101141.58+284559.07",
    "WDJ091336.37+443405.41",
    "WDJ042944.71-035422.00",
    "WDJ073635.21+411828.68",
)


def _load_hollands_benchmarks(table_path: Path) -> tuple[str, ...]:
    if not table_path.exists():
        return ()
    return tuple(
        line.strip()
        for line in table_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )


def _select_labels(
    sub_df: pd.DataFrame,
    explicit_ids: tuple[str, ...],
    top_n: int,
) -> tuple[str, ...]:
    present = set(sub_df["star_id"].astype(str))
    chosen = [sid for sid in explicit_ids if sid in present]
    if top_n > 0 and not sub_df.empty:
        ranked = (
            sub_df.iloc[np.argsort(-sub_df["duv_abs"].to_numpy(dtype=np.float64))][
                "star_id"
            ]
            .astype(str)
            .tolist()
        )
        for sid in ranked[:top_n]:
            if sid not in chosen:
                chosen.append(sid)
    return tuple(chosen)


def _build_disc_records(
    stars: list[str], catalogue_idx: pd.DataFrame, spectra_dir: Path
) -> list[dict[str, object]]:
    gaussian_kernel = np.exp(-0.5 * (np.arange(-5, 6) / 1.2) ** 2)
    gaussian_kernel /= gaussian_kernel.sum()
    records: list[dict[str, object]] = []
    for wdj_name in stars:
        if wdj_name not in catalogue_idx.index:
            log("figures", f"{wdj_name}: skipped (not in catalogue)", level="WARN")
            continue
        cat_entry = catalogue_idx.loc[wdj_name]
        cat_row = (
            cat_entry.iloc[0] if isinstance(cat_entry, pd.DataFrame) else cat_entry
        )
        npz_path = spectra_dir / f"{wdj_to_stem(wdj_name)}.npz"
        if not npz_path.exists():
            log(
                "figures",
                f"{wdj_name}: skipped (missing cached spectrum)",
                level="WARN",
            )
            continue
        with np.load(npz_path) as data:
            flux_sky, status = clean_spectrum(
                data["w_nm"], data["flux"], ivar=data["ivar"], mask_sky=True
            )
        if status != "ok" or flux_sky is None:
            log("figures", f"{wdj_name}: skipped ({status})", level="WARN")
            continue
        colour_metrics = spectrum_to_colour(flux_sky)
        if colour_metrics is None:
            log("figures", f"{wdj_name}: skipped (non_positive_flux)", level="WARN")
            continue
        flux_display = np.convolve(
            np.pad(flux_sky, 5, mode="edge"), gaussian_kernel, mode="valid"
        )
        records.append(
            {
                "wdj": wdj_name,
                "spt": str(cat_row["specType"]),
                "teff": float(cat_row["TEFF"]),
                "f_sky": flux_sky,
                "f_smooth": flux_display,
                "col": colour_metrics,
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot disc visualisation panels and CIE 1931 chromaticity diagrams."
    )
    parser.add_argument(
        "--stars",
        nargs="+",
        default=[
            "WDJ091336.37+443405.41",
            "WDJ042944.71-035422.00",
            "WDJ223250.55+035845.32",
            "WDJ151417.00+142354.21",
        ],
        help="Target WDJ designations for stellar disc and spectrum panels.",
    )
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--subsamples",
        nargs="*",
        default=["DQ", "DZ"],
        help="Spectral-type prefixes for zoomed CIE diagrams (pass 'none' to disable).",
    )
    parser.add_argument(
        "--label-ids",
        nargs="*",
        default=list(DEFAULT_CALLOUT_IDS),
        help="Explicit WDJ designations to annotate on CIE diagrams.",
    )
    parser.add_argument(
        "--top-labels",
        type=int,
        default=0,
        help="Automatically annotate the top N largest |d_uv| stars per CIE diagram.",
    )
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        default=(0.20, 0.55, 0.18, 0.52),
        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
        help="CIE 1931 (x, y) axis limits.",
    )
    parser.add_argument(
        "--include-individual",
        action="store_true",
        help="Also write standalone per-star disc visualisation figures.",
    )
    parser.add_argument("--skip-discs", action="store_true", help="Skip disc panels.")
    parser.add_argument("--skip-cie", action="store_true", help="Skip CIE diagrams.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tag = args.out_dir.name

    if not args.skip_discs and args.stars:
        out_path = args.out or (
            args.out_dir
            / "figures"
            / "discs"
            / f"{run_tag}_disc_visualisations_composite.png"
        )
        catalogue_idx = load_catalogue(args.catalogue).set_index("WDJname")
        records = _build_disc_records(
            args.stars, catalogue_idx, args.cache_dir / "spectra"
        )
        if records:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            plot_disc_visualisations(records, out_path)
            log("figures", f"Saved {out_path.with_suffix('')} (PNG and PDF)")

            if args.include_individual:
                indiv_dir = out_path.parent / "individual"
                indiv_dir.mkdir(parents=True, exist_ok=True)
                for rec in records:
                    stem = f"{wdj_to_stem(str(rec['wdj']))}_{rec['spt']}_disc_visualisation"
                    plot_disc_visualisations([rec], indiv_dir / f"{stem}.png")
                log(
                    "figures",
                    f"Saved {len(records)} individual disc figures (PNG and PDF) in {indiv_dir}",
                )

    if args.skip_cie:
        return

    chrom_csv = args.out_dir / "tables" / f"{run_tag}_chromaticities.csv"
    if not chrom_csv.exists():
        log(
            "figures",
            f"No chromaticities table at {chrom_csv}; skipping CIE plots.",
            level="WARN",
        )
        return

    fig_dir = args.out_dir / "figures" / "chromaticity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    chrom_df = pd.read_csv(chrom_csv)
    chrom_df = chrom_df.loc[~chrom_df["star_id"].isin(list(EXCLUDED_CALIBRATION_ARTEFACTS))]
    benchmark_ids = _load_hollands_benchmarks(
        ROOT_DIR / "data" / "raw" / "hollands2026_stars.txt"
    )
    explicit_labels = tuple(args.label_ids or ())
    bounds = tuple(args.bounds)

    saved_names: list[str] = []
    all_labels = _select_labels(chrom_df, explicit_labels, args.top_labels)
    plot_cie_diagram(
        chrom_df,
        fig_dir / f"{run_tag}_chromaticity_all.png",
        bounds=bounds,
        label_ids=all_labels,
        label_offsets=CALLOUT_OFFSETS_PT,
        benchmark_ids=benchmark_ids,
    )
    saved_names.append(f"{run_tag}_chromaticity_all")

    raw_subsamples: list[str] = cast(list[str], args.subsamples or [])
    prefixes = [
        p.strip()
        for p in raw_subsamples
        if p.strip() and p.strip().lower() != "none"
    ]
    spt_series: pd.Series = chrom_df["specType"].astype(str)
    spt_upper = spt_series.str.upper()
    for prefix in prefixes:
        sub_df = chrom_df.loc[spt_upper.str.startswith(prefix.upper())]
        if sub_df.empty:
            continue
        sub_labels = _select_labels(sub_df, explicit_labels, args.top_labels)
        stem = f"{run_tag}_chromaticity_{prefix.lower()}"
        plot_cie_diagram(
            sub_df,
            fig_dir / f"{stem}.png",
            bounds=bounds,
            label_ids=sub_labels,
            label_offsets=CALLOUT_OFFSETS_PT,
            benchmark_ids=benchmark_ids,
        )
        saved_names.append(stem)

    log("figures", f"Saved {', '.join(saved_names)} (PNG and PDF) in {fig_dir}")


if __name__ == "__main__":
    main()
