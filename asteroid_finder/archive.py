"""NOIRLab Astro Data Archive: find suitable nights and download only the chips needed."""
import datetime as dt
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.time import Time

from .orbit import patch_centres, wrap

log = logging.getLogger(__name__)
API = "https://astroarchive.noirlab.edu/api"
FIELD_RADIUS = 1.1  # degrees, DECam
DRIFT = 0.4  # degrees the patch may move away from the requested position
CHIP_RADIUS = 0.17  # half-diagonal of one chip, degrees
CHIP_MB = 5.2  # typical compressed size of one chip
FILTERS = ("g", "r", "i", "z", "VR")
COLUMNS = ["md5sum", "ra_center", "dec_center", "exposure", "ifilter", "caldat", "dateobs_center", "proposal", "release_date"]


class ArchiveError(RuntimeError):
    pass


def separation(ra1, dec1, ra2, dec2):
    """Angular distance in degrees."""
    d1, d2 = np.radians(dec1), np.radians(dec2)
    h = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin(np.radians(wrap(np.asarray(ra2) - ra1)) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def _find(search, tries=4):
    body = {"outfields": COLUMNS, "search": search}
    for k in range(tries):
        try:
            r = requests.post(f"{API}/adv_search/find/?limit=100000", json=body, timeout=300)
            if r.status_code == 200:
                return r.json()[1:]
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except (requests.RequestException, ValueError) as e:
            err = str(e)
        log.warning("archive search failed (%s), retrying", err)
        time.sleep(5 * (k + 1))
    raise ArchiveError(f"archive search failed: {err}")


def search(ra, dec, radius, start="2012-09-01", end=None, min_exposure=40, today=None):
    """Public DECam exposures that may cover a circle of ``radius`` degrees."""
    today = today or dt.date.today().isoformat()
    reach = radius + FIELD_RADIUS + DRIFT
    half = min(180.0, reach / max(np.cos(np.radians(min(89.0, abs(dec) + reach))), 0.02))
    lo, hi = ra - half, ra + half
    if half >= 180:
        spans = [(0, 360)]
    elif lo < 0:
        spans = [(0, hi), (lo + 360, 360)]
    elif hi > 360:
        spans = [(lo, 360), (0, hi - 360)]
    else:
        spans = [(lo, hi)]
    rows = []
    for a, b in spans:
        rows += _find([
            ["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"], ["obs_type", "object"],
            ["caldat", start, end or today], ["ra_center", a, b], ["dec_center", dec - reach, dec + reach],
            ["exposure", min_exposure, 10000],
        ])
    df = pd.DataFrame(rows, columns=COLUMNS if not rows else None)
    if not len(df):
        return df
    df = df[COLUMNS].drop_duplicates("md5sum")
    df = df[df.release_date.fillna("9999").str[:10] <= today]
    df = df[separation(ra, dec, df.ra_center, df.dec_center) < reach].copy()
    df["filt"] = df.ifilter.fillna("?").str.split().str[0]
    df = df[df.filt.isin(FILTERS)]
    df["t"] = pd.to_datetime(df.dateobs_center, utc=True, format="mixed")
    # the archive can hold several reductions of one exposure: keep one
    return df.sort_values("t").drop_duplicates(["dateobs_center"]).reset_index(drop=True)


def windows(df, window=7, min_nights=3, min_frames=6, min_span=0.8):
    """Groups of nights close enough in time to link one object, best first."""
    cols = ["start", "end", "nights", "frames", "filters", "proposals"]
    if not len(df):
        return pd.DataFrame(columns=cols)
    nights = []
    for (day, filt), g in df.groupby(["caldat", "filt"]):
        span = (g.t.max() - g.t.min()).total_seconds() / 3600
        if len(g) >= min_frames and span >= min_span:
            nights.append(dict(day=pd.Timestamp(day), night=day, filt=filt, n=len(g), prop=g.proposal.iloc[0]))
    if not nights:
        return pd.DataFrame(columns=cols)
    n = pd.DataFrame(nights).sort_values("n", ascending=False).drop_duplicates("day").sort_values("day").reset_index(drop=True)
    out, i = [], 0
    while i < len(n):
        w = n[(n.day >= n.day[i]) & (n.day < n.day[i] + pd.Timedelta(days=window))]
        if len(w) < min_nights:
            i += 1
            continue
        out.append(dict(start=w.night.iloc[0], end=w.night.iloc[-1], nights=list(w.night), frames=list(w.n),
                        filters=list(w.filt), proposals=",".join(sorted(set(w.prop.fillna("?"))))))
        i += len(w)
    o = pd.DataFrame(out, columns=cols)
    if len(o):
        score = [min(len(x), 5) * 100 + min(min(f), 24) for x, f in zip(o.nights, o.frames)]
        o = o.assign(score=score).sort_values(["score", "start"], ascending=False).drop(columns="score").reset_index(drop=True)
    return o


def select(df, win, ra, dec, radius, max_frames=12, max_nights=4):
    """Choose evenly spaced exposures, one filter per night, and the patch centre of each night."""
    order = sorted(range(len(win["nights"])), key=lambda k: -win["frames"][k])[:max_nights]
    groups = [df[(df.caldat == win["nights"][k]) & (df.filt == win["filters"][k])].sort_values("t") for k in sorted(order)]
    mjd = [Time(g.t.iloc[len(g) // 2].to_pydatetime()).mjd for g in groups]
    out = []
    for g, (cra, cdec) in zip(groups, patch_centres(ra, dec, mjd)):
        night = g.caldat.iloc[0]
        g = g[separation(cra, cdec, g.ra_center, g.dec_center) < radius + FIELD_RADIUS - CHIP_RADIUS]
        if not len(g):
            log.warning("%s: no exposure covers the patch, night left out", night)
            continue
        idx = np.unique(np.linspace(0, len(g) - 1, min(max_frames, len(g))).round().astype(int))
        out.append(g.iloc[idx].assign(night=night, cra=cra, cdec=cdec))
    if len(out) < 3:
        raise ArchiveError("fewer than three nights cover this patch; try another --choice or a larger radius")
    return pd.concat(out, ignore_index=True)


def offsets(heads):
    """Chip centres relative to the pointing, from the linear part of each chip's sky coordinates.

    Good to 0.01 degrees. The CENRA1 keyword would be simpler, but older files do not have it.
    """
    out = {}
    for i, h in enumerate(heads):
        if i and h.get("CRPIX1") is not None:
            x, y = h["NAXIS1"] / 2 - h["CRPIX1"], h["NAXIS2"] / 2 - h["CRPIX2"]
            out[i] = (h["CD1_1"] * x + h["CD1_2"] * y, h["CD2_1"] * x + h["CD2_2"] * y)
    if not out:
        raise ValueError("no sky coordinates in the headers")
    return out


def _layout(md5, tries=4):
    """{HDU number: (east, north) offset in degrees} of the chips of one exposure, from its headers."""
    for k in range(tries):
        try:
            r = requests.get(f"{API}/header/{md5}/?format=json", timeout=120)
            r.raise_for_status()
            return offsets(r.json())
        except (requests.RequestException, ValueError, KeyError, IndexError) as e:
            log.debug("header %s: %s", md5, e)
            time.sleep(5 * (k + 1))
    return None


def layouts(sel):
    """One chip layout per night. The camera never turns, so one header serves all exposures of a night."""
    first = {n: list(g.md5sum) for n, g in sel.groupby("night")}
    with ThreadPoolExecutor(4) as ex:
        out = dict(zip(first, ex.map(lambda m: _layout(m[len(m) // 2]), first.values())))
    spare = next((v for v in out.values() if v), None)
    if spare is None:
        raise ArchiveError("the archive did not return any image headers; try again later")
    return {n: v or spare for n, v in out.items()}


def chips(row, layout, radius):
    """HDU numbers of one exposure whose chip overlaps that night's patch."""
    dec = row.dec_center + np.array([v[1] for v in layout.values()])
    ra = row.ra_center + np.array([v[0] for v in layout.values()]) / np.cos(np.radians(dec))
    near = separation(row.cra, row.cdec, ra, dec) < radius + CHIP_RADIUS
    return [i for i, ok in zip(layout, near) if ok]


def _fetch(job):
    md5, hdus, path = job
    if os.path.exists(path):
        return path
    url = f"{API}/retrieve/{md5}/?hdus=" + ",".join(map(str, [0, *hdus]))
    part = path + ".part"
    for k in range(6):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                want, got = int(r.headers.get("Content-Length") or 0), 0
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        got += len(block)
            if want and got < want:
                continue  # connection dropped early
            with fits.open(part) as h:
                h[-1].data  # a truncated file fails here
            os.replace(part, path)
            return path
        except Exception as e:  # network and FITS errors alike: try again
            log.debug("download %s: %s", md5, e)
            time.sleep(3 * (k + 1))
    if os.path.exists(part):
        os.remove(part)
    return None


def download(sel, radius, folder, threads=24, chunk=4):
    """Download the needed chips. Returns one row per local file: path, md5sum, night."""
    os.makedirs(folder, exist_ok=True)
    plan = layouts(sel)
    need = [chips(r, plan[r.night], radius) for r in sel.itertuples()]
    jobs, meta = [], []
    for r, hdus in zip(sel.itertuples(), need):
        for i in range(0, len(hdus), chunk):
            part = hdus[i:i + chunk]
            jobs.append((r.md5sum, part, os.path.join(folder, f"{r.md5sum}_{part[0]}-{part[-1]}_{len(part)}.fits")))
            meta.append(dict(md5sum=r.md5sum, night=r.night))
    log.info("downloading %d chips from %d exposures (about %.1f GB)", sum(len(j[1]) for j in jobs), len(sel),
             sum(len(j[1]) for j in jobs) * CHIP_MB / 1000)
    paths, told = [], time.time()
    with ThreadPoolExecutor(threads) as ex:
        for p in ex.map(_fetch, jobs):
            paths.append(p)
            if time.time() - told > 30:
                told = time.time()
                log.info("  %d%%", 100 * len(paths) // len(jobs))
    bad = sum(p is None for p in paths)
    if bad:
        log.warning("%d of %d downloads failed and are left out", bad, len(jobs))
    out = pd.DataFrame([dict(path=p, **m) for p, m in zip(paths, meta) if p])
    if not len(out):
        raise ArchiveError("nothing could be downloaded for this area")
    return out
