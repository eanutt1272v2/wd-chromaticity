from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from wd_colour import DEFAULT_CACHE_DIR, DEFAULT_CATALOGUE_PATH, DEFAULT_OUTPUT_DIR
from wd_colour.colorimetry import as_float, clean_spectrum, log, spectrum_to_colour
from wd_colour.desi import (
    CatalogueCuts,
    filter_catalogue,
    load_catalogue,
    stream_spectra,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute CIE 1931 and sRGB chromaticities for DESI DR1 white dwarfs."
    )
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--spec-types", nargs="*", default=["DZ", "DZA", "DZB", "DQ", "DQpec"]
    )
    parser.add_argument("--max-teff", type=float, default=9000.0)
    parser.add_argument("--min-snr", type=float, default=3.5)
    parser.add_argument("--max-masked", type=float, default=0.2)
    parser.add_argument("--max-contam", type=float, default=0.1)
    parser.add_argument("--min-pwd", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--keep-na-sky", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tag = args.out_dir.name
    tables_dir = args.out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    cuts = CatalogueCuts(
        min_snr=args.min_snr,
        max_contam=args.max_contam,
        max_masked=args.max_masked,
        min_pwd=args.min_pwd,
        spec_types=tuple(args.spec_types),
        max_teff=args.max_teff,
    )
    filtered = filter_catalogue(load_catalogue(args.catalogue), cuts)
    if args.limit is not None:
        filtered = filtered.head(args.limit)

    records: list[dict[str, object]] = []
    rejected: list[dict[str, str]] = []
    rejection_counts: Counter[str] = Counter()

    for star_id, spec_type, teff_k, wave_nm, flux, ivar in stream_spectra(
        filtered, args.cache_dir, workers=args.workers, cache_only=args.cache_only
    ):
        flux_1nm, status = clean_spectrum(
            wave_nm, flux, ivar=ivar, mask_sky=not args.keep_na_sky
        )
        if status != "ok" or flux_1nm is None:
            rejected.append(
                {"star_id": star_id, "specType": spec_type, "reason": status}
            )
            rejection_counts[status] += 1
            continue

        colour_metrics = spectrum_to_colour(flux_1nm)
        if colour_metrics is None:
            rejected.append(
                {
                    "star_id": star_id,
                    "specType": spec_type,
                    "reason": "non_positive_flux",
                }
            )
            rejection_counts["non_positive_flux"] += 1
            continue

        records.append(
            {
                "star_id": star_id,
                "specType": spec_type,
                "TEFF": teff_k,
                **colour_metrics,
            }
        )

    results_df = (
        pd.DataFrame(records).sort_values("duv_abs", ascending=False)
        if records
        else pd.DataFrame()
    )
    results_df.to_csv(tables_dir / f"{run_tag}_chromaticities.csv", index=False)
    if not results_df.empty:
        results_df[results_df["is_outlier"]].to_csv(
            tables_dir / f"{run_tag}_outliers.csv", index=False
        )
    pd.DataFrame(rejected).to_csv(tables_dir / f"{run_tag}_rejected.csv", index=False)

    n_outliers = (
        int(as_float(results_df["is_outlier"].astype(int).sum()))
        if not results_df.empty
        else 0
    )
    log(
        "survey",
        f"Valid: {len(results_df)} | Outliers: {n_outliers} | Rejected: {len(rejected)}",
    )


if __name__ == "__main__":
    main()
