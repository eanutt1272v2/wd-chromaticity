from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wd_colour import DEFAULT_CACHE_DIR, DEFAULT_CATALOGUE_PATH, DEFAULT_OUTPUT_DIR
from wd_colour.colourimetry import clean_spectrum, log, spectrum_to_colour, wdj_to_stem
from wd_colour.desi import load_catalogue
from wd_colour.plotting import plot_cie_diagram, plot_disc_visualisations

CALLOUT_OFFSETS_PT: dict[str, tuple[float, float, str]] = {
    "WDJ091336.37+443405.41": (-16.0, 14.0, "right"),
    "WDJ042944.71-035422.00": (-24.0, 6.0, "right"),
    "WDJ223250.55+035845.32": (18.0, -16.0, "left"),
    "WDJ151417.00+142354.21": (-22.0, -26.0, "right"),
    "WDJ223224.01-074434.26": (22.0, -32.0, "left"),
    "WDJ101141.58+284559.07": (14.0, -18.0, "left"),
    "WDJ073635.21+411828.68": (14.0, 14.0, "left"),
    "WDJ221414.67+092325.32": (16.0, -12.0, "left"),
}
EXCLUDED_CALIBRATION_ARTEFACTS = frozenset({"WDJ230118.48+190745.08"})
DQ_CALLOUT_IDS = (
    "WDJ223250.55+035845.32",
    "WDJ151417.00+142354.21",
    "WDJ223224.01-074434.26",
    "WDJ101141.58+284559.07",
)
DZ_CALLOUT_IDS = (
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


def _build_disc_records(
    stars: list[str], catalogue_idx: pd.DataFrame, spectra_dir: Path
) -> list[dict[str, object]]:
    gaussian_kernel = np.exp(-0.5 * (np.arange(-5, 6) / 1.2) ** 2)
    gaussian_kernel /= gaussian_kernel.sum()
    records: list[dict[str, object]] = []
    for wdj_name in stars:
        cat_entry = catalogue_idx.loc[wdj_name]
        cat_row = (
            cat_entry.iloc[0] if isinstance(cat_entry, pd.DataFrame) else cat_entry
        )
        with np.load(spectra_dir / f"{wdj_to_stem(wdj_name)}.npz") as data:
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
    run_tag = DEFAULT_OUTPUT_DIR.name
    default_out = (
        DEFAULT_OUTPUT_DIR
        / "figures"
        / "discs"
        / f"{run_tag}_disc_visualisations_composite.png"
    )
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
    )
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument(
        "--include-individual",
        action="store_true",
        help="Also write standalone per-star disc visualisation figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalogue_idx = load_catalogue(args.catalogue).set_index("WDJname")
    records = _build_disc_records(args.stars, catalogue_idx, args.cache_dir / "spectra")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_disc_visualisations(records, args.out)
    log("figures", f"Saved {args.out.with_suffix('')} (PNG and PDF)")

    if args.include_individual:
        indiv_dir = args.out.parent / "individual"
        indiv_dir.mkdir(parents=True, exist_ok=True)
        for rec in records:
            stem = f"{wdj_to_stem(str(rec['wdj']))}_{rec['spt']}_disc_visualisation"
            plot_disc_visualisations([rec], indiv_dir / f"{stem}.png")
        log(
            "figures",
            f"Saved {len(records)} individual disc figures (PNG and PDF) in {indiv_dir}",
        )

    run_tag = args.out_dir.name
    chrom_csv = args.out_dir / "tables" / f"{run_tag}_chromaticities.csv"
    if not chrom_csv.exists():
        return
    fig_dir = args.out_dir / "figures" / "chromaticity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    chrom_df = pd.read_csv(chrom_csv)
    chrom_df = chrom_df[~chrom_df["star_id"].isin(EXCLUDED_CALIBRATION_ARTEFACTS)]
    benchmark_ids = _load_hollands_benchmarks(Path("data/raw/hollands2026_stars.txt"))

    plot_cie_diagram(
        chrom_df,
        fig_dir / f"{run_tag}_chromaticity_all.png",
        label_ids=DQ_CALLOUT_IDS + DZ_CALLOUT_IDS,
        label_offsets=CALLOUT_OFFSETS_PT,
        benchmark_ids=benchmark_ids,
    )
    plot_cie_diagram(
        chrom_df[chrom_df["specType"].str.upper().str.startswith("DQ")],
        fig_dir / f"{run_tag}_chromaticity_dq.png",
        label_ids=DQ_CALLOUT_IDS,
        label_offsets=CALLOUT_OFFSETS_PT,
        benchmark_ids=benchmark_ids,
    )
    plot_cie_diagram(
        chrom_df[chrom_df["specType"].str.upper().str.startswith("DZ")],
        fig_dir / f"{run_tag}_chromaticity_dz.png",
        label_ids=DZ_CALLOUT_IDS,
        label_offsets=CALLOUT_OFFSETS_PT,
        benchmark_ids=benchmark_ids,
    )
    log(
        "figures",
        f"Saved {run_tag}_chromaticity_all, {run_tag}_chromaticity_dq, and {run_tag}_chromaticity_dz (PNG and PDF) in {fig_dir}",
    )


if __name__ == "__main__":
    main()
