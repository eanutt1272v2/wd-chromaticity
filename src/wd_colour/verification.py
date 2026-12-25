from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import time
from typing import Any, cast

from astropy import units as u  # type: ignore[import-untyped]
from astropy.coordinates import SkyCoord  # type: ignore[import-untyped]
from astropy.io import fits  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import requests

from .colorimetry import as_float
from .desi import LBL_BASE, SURVEY_PROGRAMMES, RangeFile, get_session, radec_to_healpix

PS1_URL = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
GAIA_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
VIZIER_URLS: tuple[str, ...] = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)

LIT_TABLES: tuple[tuple[str, str], ...] = (
    ("J/MNRAS/467/4970", "Hollands+2017 DZ"),
    ("J/ApJ/878/63", "Blouin+2019 DZ"),
    ("J/MNRAS/508/3877", "GentileFusillo+2021 WD"),
)


def _get_with_retries(
    sess: requests.Session,
    url: str,
    params: dict[str, Any],
    timeout: float = 30.0,
    attempts: int = 4,
) -> requests.Response | None:
    for attempt in range(attempts):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
        except requests.RequestException:
            pass
        if attempt + 1 < attempts:
            time.sleep(1.5 * (2**attempt))
    return None


def angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    cos_d = float(np.cos(np.deg2rad(0.5 * (dec1 + dec2))))
    return float(np.hypot((ra1 - ra2) * cos_d, dec1 - dec2) * 3600.0)


def propagate_gaia(row: dict[str, Any], target_year: float) -> tuple[float, float]:
    dt = float(target_year) - float(row.get("ref_epoch", 2016.0))
    cos_d = float(np.cos(np.deg2rad(float(row["dec"]))))
    return (
        float(row["ra"]) + (float(row["pmra"]) * dt) / (3.6e6 * cos_d),
        float(row["dec"]) + (float(row["pmdec"]) * dt) / (3.6e6),
    )


def query_gaia_dr3(
    sess: requests.Session,
    ra_j2000: float,
    dec_j2000: float,
    radius_arcsec: float = 25.0,
) -> dict[str, Any] | None:
    adql = (
        "SELECT TOP 10 source_id, ra, dec, parallax, pmra, pmdec, ref_epoch, ruwe "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_j2000:.7f}, {dec_j2000:.7f}, {radius_arcsec / 3600.0:.7f}))"
    )
    resp = _get_with_retries(
        sess,
        GAIA_URL,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
    )
    if resp is None:
        return None
    df = pd.read_csv(io.StringIO(resp.text))
    if df.empty:
        return None
    seps = []
    for _, row in df.iterrows():
        rd: dict[str, Any] = row.to_dict()
        ra0, dec0 = (
            propagate_gaia(rd, 2000.0)
            if np.isfinite(rd.get("pmra", np.nan))
            else (float(rd["ra"]), float(rd["dec"]))
        )
        seps.append(angular_sep_arcsec(ra_j2000, dec_j2000, ra0, dec0))
    df["j2000_sep"] = seps
    return df.sort_values("j2000_sep").iloc[0].to_dict()


def query_ps1(
    sess: requests.Session,
    ra_j2000: float,
    dec_j2000: float,
    gaia_row: dict[str, Any] | None,
) -> dict[str, Any] | None:
    cols = "[objID,raMean,decMean,distance,epochMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,zMeanPSFMag]"
    resp = _get_with_retries(
        sess,
        PS1_URL,
        params={
            "ra": ra_j2000,
            "dec": dec_j2000,
            "radius": 10.0 / 3600.0,
            "columns": cols,
        },
    )
    if resp is None:
        return None
    df = pd.read_csv(io.StringIO(resp.text))
    if df.empty:
        return None
    has_pm = gaia_row is not None and np.isfinite(gaia_row.get("pmra", np.nan))
    seps = []
    for _, row in df.iterrows():
        ep = as_float(row["epochMean"])
        yr = (
            2000.0 + (ep - 51544.5) / 365.25
            if np.isfinite(ep) and ep > 40000.0
            else 2012.5
        )
        if has_pm and gaia_row is not None:
            ra_p, dec_p = propagate_gaia(gaia_row, yr)
            seps.append(
                angular_sep_arcsec(
                    ra_p, dec_p, as_float(row["raMean"]), as_float(row["decMean"])
                )
            )
        else:
            seps.append(as_float(row["distance"]) * 3600.0)
    df["prop_sep"] = seps
    best = df.sort_values("prop_sep").iloc[0]
    g, rm, im = (
        float(best["gMeanPSFMag"]),
        float(best["rMeanPSFMag"]),
        float(best["iMeanPSFMag"]),
    )
    ok = min(g, rm, im) > -900.0
    return {
        "ps1_objID": str(int(best["objID"])),
        "pm_sep_arcsec": float(best["prop_sep"]) if has_pm else np.nan,
        "ps1_g_minus_r": (g - rm) if ok else np.nan,
        "ps1_r_minus_i": (rm - im) if ok else np.nan,
    }


def query_literature(ra_deg: float, dec_deg: float) -> str:
    coord = f"{ra_deg:.6f} {dec_deg:+.6f}"

    def check_vizier(entry: tuple[str, str]) -> str | None:
        cat_id, label = entry
        sess = get_session()
        for viz_url in VIZIER_URLS:
            try:
                resp = sess.get(
                    viz_url,
                    params={
                        "-source": cat_id,
                        "-c": coord,
                        "-c.rs": "15.0",
                        "-out.max": "3",
                        "-out": "_r,_RAJ2000,_DEJ2000",
                    },
                    timeout=10.0,
                )
                if resp.status_code != 200:
                    continue
                for line in resp.text.splitlines():
                    s = line.strip()
                    if not s or s.startswith(("#", "-", "_")):
                        continue
                    first_tok = s.split("\t", 1)[0].strip()
                    try:
                        float(first_tok)
                        return label
                    except ValueError:
                        continue
                return None
            except requests.RequestException:
                continue
        return None

    with ThreadPoolExecutor(max_workers=len(LIT_TABLES)) as pool:
        hits = [res for res in pool.map(check_vizier, LIT_TABLES) if res is not None]
    return "; ".join(hits) if hits else "none"


def dichroic_overlap_zscore(
    sess: requests.Session, ra_deg: float, dec_deg: float
) -> float:
    pix = int(radec_to_healpix(ra_deg, dec_deg))
    grp = pix // 100
    for survey, prog in SURVEY_PROGRAMMES:
        url = f"{LBL_BASE}/{survey}/{prog}/{grp}/{pix}/coadd-{survey}-{prog}-{pix}.fits"
        try:
            hdul_ctx: Any = cast(Any, fits).open(
                RangeFile(sess, url), mode="readonly", memmap=False, lazy_load_hdus=True
            )
            with hdul_ctx as hdul:
                if "FIBERMAP" not in hdul:
                    continue
                fm: Any = hdul["FIBERMAP"].data
                d2 = (
                    (np.asarray(fm["TARGET_RA"]) - ra_deg) * np.cos(np.deg2rad(dec_deg))
                ) ** 2 + (np.asarray(fm["TARGET_DEC"]) - dec_deg) ** 2
                best = int(np.nanargmin(d2))
                if d2[best] > (12.0 / 3600.0) ** 2:
                    continue
                stats: dict[str, tuple[float, float]] = {}
                for arm in ("B", "R"):
                    w_nm = np.asarray(hdul[f"{arm}_WAVELENGTH"].data, dtype=float) * 0.1
                    f = np.asarray(hdul[f"{arm}_FLUX"].section[best], dtype=float)
                    iv = np.asarray(hdul[f"{arm}_IVAR"].section[best], dtype=float)
                    m = (w_nm >= 574.0) & (w_nm <= 582.0) & np.isfinite(f) & (iv > 0)
                    if np.any(m):
                        wsum = float(np.sum(iv[m]))
                        stats[arm] = (
                            float(np.sum(f[m] * iv[m]) / wsum),
                            1.0 / float(np.sqrt(wsum)),
                        )
                if "B" in stats and "R" in stats:
                    return (stats["B"][0] - stats["R"][0]) / float(
                        np.hypot(stats["B"][1], stats["R"][1])
                    )
                return np.nan
        except FileNotFoundError:
            continue
    return np.nan


def estimate_distance_and_ebv(
    ra_deg: float, dec_deg: float, parallax_mas: float
) -> tuple[float, float]:
    if not np.isfinite(parallax_mas) or parallax_mas <= 0.0:
        return np.nan, np.nan
    dist_pc = float(1000.0 / parallax_mas)
    gal_coord: Any = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    gal_b = float(gal_coord.galactic.b.rad)
    sin_b = max(abs(float(np.sin(gal_b))), 0.12)
    z_pc = abs(dist_pc * float(np.sin(gal_b)))
    ebv = float(0.03 * (1.0 - np.exp(-z_pc / 125.0)) / sin_b)
    return dist_pc, ebv
