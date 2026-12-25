from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import io
from pathlib import Path
import threading
import time
from typing import Any, cast

from astropy import units as u  # type: ignore[import-untyped]
from astropy.io import fits  # type: ignore[import-untyped]
from astropy_healpix import HEALPix  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import requests

from .colorimetry import as_float, log, wdj_to_stem

LBL_BASE = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix"
SURVEY_PROGRAMMES: tuple[tuple[str, str], ...] = (
    ("main", "bright"),
    ("main", "dark"),
    ("sv3", "bright"),
    ("sv3", "dark"),
)

ARM_LIMITS_A: dict[str, tuple[float, float]] = {
    "B": (3600.0, 5780.0),
    "R": (5740.0, 7560.0),
    "Z": (7520.0, 9824.0),
}
COADD_WAVE_A: NDArray[np.float64] = np.arange(3600.0, 9824.5, 0.8, dtype=np.float64)
WDJ_PATTERN = r"^WDJ(\d{2})(\d{2})(\d{2}\.\d+)([+-])(\d{2})(\d{2})(\d{2}\.\d+)$"

_HPX64: Any = HEALPix(nside=64, order="nested")
_THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class CatalogueCuts:
    min_snr: float = 3.5
    max_contam: float = 0.1
    max_masked: float = 0.2
    min_pwd: float = 0.5
    spec_types: tuple[str, ...] = ("DZ", "DZA", "DZB", "DQ", "DQpec")
    max_teff: float | None = 9000.0


def radec_to_healpix(ra_deg: Any, dec_deg: Any) -> NDArray[np.int64]:
    raw: Any = _HPX64.lonlat_to_healpix(ra_deg * u.deg, dec_deg * u.deg)
    return cast(NDArray[np.int64], np.array(raw, dtype=np.int64))


def get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


class RangeFile(io.RawIOBase):
    BLOCK = 65536

    def __init__(self, sess: requests.Session, url: str, retries: int = 5) -> None:
        self.sess = sess
        self.url = url
        self.retries = retries
        self.pos = 0
        self.size: int | None = None
        self._blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, int(offset))
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + int(offset))
        elif whence == io.SEEK_END:
            if self.size is None:
                self._fetch_block(0)
            self.pos = max(0, (self.size or 0) + int(offset))
        return self.pos

    def _fetch_block(self, idx: int) -> bytes:
        if idx in self._blocks:
            return self._blocks[idx]
        start = idx * self.BLOCK
        if self.size is not None and start >= self.size:
            return b""
        end = start + self.BLOCK - 1
        hdr = {"Range": f"bytes={start}-{end}"}
        for attempt in range(self.retries):
            resp = self.sess.get(self.url, headers=hdr, timeout=(10, 60))
            if resp.status_code == 404:
                raise FileNotFoundError(self.url)
            if resp.status_code in (200, 206):
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                    self.size = int(cr.rsplit("/", 1)[1])
                data = (
                    resp.content[start : end + 1]
                    if resp.status_code == 200
                    else resp.content
                )
                self._blocks[idx] = data
                return data
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (2**attempt))
                continue
            resp.raise_for_status()
        raise RuntimeError(f"Repeated transient HTTP failure for {self.url}")

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        if n < 0:
            if self.size is None:
                self._fetch_block(0)
            n = max(0, (self.size or 0) - self.pos)
        out = bytearray()
        rem = n
        while rem > 0:
            b_idx, b_off = divmod(self.pos, self.BLOCK)
            blk = self._fetch_block(b_idx)
            if not blk or b_off >= len(blk):
                break
            take = min(rem, len(blk) - b_off)
            out.extend(blk[b_off : b_off + take])
            self.pos += take
            rem -= take
        return bytes(out)


def load_catalogue(catalogue_path: Path) -> pd.DataFrame:
    usecols = {
        "WDJname",
        "specType",
        "TEFF",
        "SN_B",
        "SN_R",
        "fractionMasked_B",
        "fractionMasked_R",
        "pwd_DESI",
        "fluxContamination_DESI",
        "primary",
    }
    df = pd.read_csv(catalogue_path, usecols=lambda c: c in usecols, low_memory=False)
    parts = df["WDJname"].astype(str).str.strip().str.extract(WDJ_PATTERN)
    valid = parts.notna().all(axis=1)
    df = df.loc[valid].copy()
    parts = parts[valid]
    sign = np.where(parts[3] == "+", 1.0, -1.0)
    df["ra_deg"] = 15.0 * (
        parts[0].astype(float)
        + parts[1].astype(float) / 60.0
        + parts[2].astype(float) / 3600.0
    )
    df["dec_deg"] = sign * (
        parts[4].astype(float)
        + parts[5].astype(float) / 60.0
        + parts[6].astype(float) / 3600.0
    )
    return df


def filter_catalogue(df: pd.DataFrame, cuts: CatalogueCuts) -> pd.DataFrame:
    log("filter", f"Starting valid-coordinate rows: {len(df)}")
    out = df

    def apply_cut(mask: Any, label: str) -> None:
        nonlocal out
        before = len(out)
        out = out.loc[mask]
        after = len(out)
        pct = 100.0 * after / before if before else 0.0
        log("filter", f"{label:<36} {before:>6} -> {after:>6} ({pct:5.1f}% kept)")

    if "primary" in out.columns:
        apply_cut(
            out["primary"].astype(str).str.strip().str.lower().isin({"true", "1", "t"}),
            "primary == True",
        )
    sn_b_floor = max(2.0, 0.35 * cuts.min_snr)
    apply_cut(
        (out["SN_R"] >= cuts.min_snr) & (out["SN_B"] >= sn_b_floor),
        f"SN_R >= {cuts.min_snr:g} & SN_B >= {sn_b_floor:.2g}",
    )
    apply_cut(
        (out["fractionMasked_B"] <= cuts.max_masked)
        & (out["fractionMasked_R"] <= cuts.max_masked),
        f"fractionMasked <= {cuts.max_masked:g}",
    )
    apply_cut(out["pwd_DESI"] >= cuts.min_pwd, f"pwd_DESI >= {cuts.min_pwd:g}")
    apply_cut(
        out["fluxContamination_DESI"].fillna(0.0) <= cuts.max_contam,
        f"fluxContamination <= {cuts.max_contam:g}",
    )
    if cuts.spec_types:
        wanted = {s.strip().upper() for s in cuts.spec_types}
        apply_cut(
            out["specType"].astype(str).str.strip().str.upper().isin(wanted),
            f"specType in {sorted(wanted)}",
        )
    if cuts.max_teff is not None:
        apply_cut(
            out["TEFF"].notna() & (out["TEFF"] <= cuts.max_teff),
            f"TEFF <= {cuts.max_teff:g} K",
        )
    return out


def coadd_target(
    hdul: Any, arm_waves: dict[str, NDArray[np.float64]], row_idx: int
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    num: NDArray[np.float64] = np.zeros_like(COADD_WAVE_A)
    den: NDArray[np.float64] = np.zeros_like(COADD_WAVE_A)
    for arm, w in arm_waves.items():
        w_lo, w_hi = ARM_LIMITS_A[arm]
        f: NDArray[np.float64] = np.array(
            hdul[f"{arm}_FLUX"].section[row_idx], dtype=np.float64
        )
        iv: NDArray[np.float64] = np.array(
            hdul[f"{arm}_IVAR"].section[row_idx], dtype=np.float64
        )
        ok = (w >= w_lo) & (w <= w_hi) & np.isfinite(f) & np.isfinite(iv) & (iv > 0.0)
        if np.count_nonzero(ok) < 20:
            continue
        w_ok = w[ok]
        in_arm: NDArray[np.bool_] = (COADD_WAVE_A >= w_ok[0]) & (
            COADD_WAVE_A <= w_ok[-1]
        )
        iv_i: NDArray[np.float64] = np.interp(COADD_WAVE_A[in_arm], w_ok, iv[ok])
        num[in_arm] += np.interp(COADD_WAVE_A[in_arm], w_ok, f[ok]) * iv_i
        den[in_arm] += iv_i
    good = den > 0.0
    flux = np.where(good, num / np.where(good, den, 1.0), np.nan)
    wave_nm: NDArray[np.float32] = np.array(COADD_WAVE_A * 0.1, dtype=np.float32)
    return (
        wave_nm,
        np.array(flux, dtype=np.float32),
        np.array(den, dtype=np.float32),
    )


SpectraRecord = tuple[
    str, str, float, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]
]
TargetTuple = tuple[str, str, float, float, float]


def _process_tile(
    pix: int,
    targets: list[TargetTuple],
    spec_dir: Path,
    tol_deg: float,
) -> tuple[list[SpectraRecord], int]:
    pending: list[TargetTuple] = list(targets)
    grp = pix // 100
    extracted: list[SpectraRecord] = []
    sess = get_session()
    tol2 = tol_deg**2

    for survey, prog in SURVEY_PROGRAMMES:
        if not pending:
            break
        url = f"{LBL_BASE}/{survey}/{prog}/{grp}/{pix}/coadd-{survey}-{prog}-{pix}.fits"
        try:
            hdul_ctx: Any = cast(Any, fits).open(
                RangeFile(sess, url), mode="readonly", memmap=False, lazy_load_hdus=True
            )
            with hdul_ctx as hdul:
                if "FIBERMAP" not in hdul:
                    continue
                fm: Any = hdul["FIBERMAP"].data
                tra: NDArray[np.float64] = np.asarray(fm["TARGET_RA"], dtype=np.float64)
                tdec: NDArray[np.float64] = np.asarray(
                    fm["TARGET_DEC"], dtype=np.float64
                )
                matched: list[tuple[TargetTuple, int]] = []
                still: list[TargetTuple] = []
                for item in pending:
                    _, _, _, ra, dec = item
                    cos_d = float(np.cos(np.deg2rad(dec)))
                    d2 = ((tra - ra) * cos_d) ** 2 + (tdec - dec) ** 2
                    best = int(np.nanargmin(d2))
                    if float(d2[best]) <= tol2:
                        matched.append((item, best))
                    else:
                        still.append(item)
                if matched:
                    arm_waves: dict[str, NDArray[np.float64]] = {
                        arm: np.array(hdul[f"{arm}_WAVELENGTH"].data, dtype=np.float64)
                        for arm in ("B", "R", "Z")
                        if f"{arm}_WAVELENGTH" in hdul
                        and f"{arm}_FLUX" in hdul
                        and f"{arm}_IVAR" in hdul
                    }
                    for (wdj, spt, teff, _, _), row_idx in matched:
                        w_nm, flux, ivar = coadd_target(hdul, arm_waves, row_idx)
                        np.savez(
                            spec_dir / f"{wdj_to_stem(wdj)}.npz",
                            w_nm=w_nm,
                            flux=flux,
                            ivar=ivar,
                        )
                        extracted.append((wdj, spt, teff, w_nm, flux, ivar))
                pending = still
        except FileNotFoundError:
            continue
        except Exception as exc:
            log("desi", f"Tile {survey}/{prog}/{pix}: {exc}", level="WARN")
    return extracted, len(pending)


def stream_spectra(
    df_sub: pd.DataFrame,
    cache_dir: Path,
    tol_arcsec: float = 12.0,
    workers: int = 3,
    log_every: int = 25,
    cache_only: bool = False,
) -> Iterator[SpectraRecord]:
    spec_dir = Path(cache_dir) / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    pix_all = radec_to_healpix(
        df_sub["ra_deg"].to_numpy(), df_sub["dec_deg"].to_numpy()
    )

    by_pix: dict[int, list[TargetTuple]] = defaultdict(list)
    hits = 0
    for (_, row), pix in zip(df_sub.iterrows(), pix_all):
        wdj = str(row["WDJname"])
        spt = str(row["specType"])
        teff = as_float(row["TEFF"])
        npz_path = spec_dir / f"{wdj_to_stem(wdj)}.npz"
        if npz_path.exists():
            hits += 1
            with np.load(npz_path) as data:
                yield (
                    wdj,
                    spt,
                    teff,
                    np.asarray(data["w_nm"], dtype=np.float32),
                    np.asarray(data["flux"], dtype=np.float32),
                    np.asarray(data["ivar"], dtype=np.float32),
                )
        elif not cache_only:
            by_pix[int(pix)].append(
                (wdj, spt, teff, as_float(row["ra_deg"]), as_float(row["dec_deg"]))
            )

    log("cache", f"Disk hits: {hits}/{len(df_sub)} | Tiles to fetch: {len(by_pix)}")
    if not by_pix:
        return

    t0, done, saved, missed = time.perf_counter(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_process_tile, p, t, spec_dir, tol_arcsec / 3600.0)
            for p, t in sorted(by_pix.items())
        ]
        for fut in as_completed(futs):
            done += 1
            extracted, n_miss = fut.result()
            saved += len(extracted)
            missed += n_miss
            if done % log_every == 0 or done == len(by_pix):
                rate = done / max(time.perf_counter() - t0, 1e-6)
                eta = (len(by_pix) - done) / max(rate, 1e-6)
                log(
                    "lbl",
                    f"Tiles {done:>4}/{len(by_pix)} | saved={saved} missed={missed} | "
                    f"{rate:.1f}/s | ETA {eta:.0f}s",
                )
            yield from extracted
