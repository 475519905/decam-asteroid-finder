"""Detect sources in single exposures and join the moving ones into tracklets.

Runs on a CPU. Reaches about 1.5 mag less deep than stacking, but also finds
objects that move too fast for the stacking velocity range.
"""
import itertools
import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import sep
from scipy.spatial import cKDTree

from .images import read
from .orbit import wrap

log = logging.getLogger(__name__)
VMAX = 1.2 * 3600 / 24  # arcsec/hour, 1.2 deg/day
TOL = 1.5  # arcsec


def _extract(job):
    chip, mjd, threshold = job
    d = read(chip)
    if d is None:
        return None
    try:
        d = np.ascontiguousarray(np.nan_to_num(d))
        b = sep.Background(d, bw=64, bh=64)
        d = d - b.back()
        o = sep.extract(d, threshold, err=b.globalrms, minarea=4, deblend_cont=0.005)
        if not len(o):
            return None
        half, _ = sep.flux_radius(d, o["x"], o["y"], 6 * o["a"], 0.5, normflux=o["flux"], subpix=5)
        flux, err, _ = sep.sum_circle(d, o["x"], o["y"], 4.0, err=b.globalrms, gain=1.0)
    except Exception as e:
        log.debug("extraction failed on %s: %s", chip.key, e)
        return None
    ra, dec = chip.wcs.all_pix2world(o["x"], o["y"], 0)
    return pd.DataFrame(dict(ra=ra, dec=dec, mjd=mjd, snr=flux / np.maximum(err, 1e-9), size=half,
                             round=o["b"] / o["a"], flag=o["flag"]))


def detect(frames, threshold=1.8, workers=None):
    jobs = [(c, f.mjd, threshold) for f in frames for c in f.chips]
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        parts = [p for p in ex.map(_extract, jobs, chunksize=4) if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def tracklets(c):
    """Straight-line, constant-speed sequences of detections within one night."""
    cols = ["ra", "dec", "vra", "vde", "snr", "n", "mjd", "source"]
    epochs = np.sort(c.mjd.unique()) if len(c) else []
    ne = len(epochs)
    if ne < 5:
        return pd.DataFrame(columns=cols)
    c = c[np.isfinite(c.ra) & np.isfinite(c.dec)].reset_index(drop=True)
    ra0, dec0 = c.ra.iloc[0], c.dec.median()
    cosd = np.cos(np.radians(dec0))
    xy = np.c_[wrap(c.ra - ra0) * cosd * 3600, (c.dec - dec0) * 3600]
    e = np.searchsorted(epochs, c.mjd)
    stars = c[(c.snr > 50) & (c.flag == 0) & (c["round"] > 0.8)]
    size = c["size"] / pd.Series(e).map(stars.groupby(e[stars.index])["size"].median()).fillna(c["size"].median()).values
    # anything seen again at the same place in another exposure is not moving
    near = cKDTree(xy).query_ball_point(xy, 1.0)
    repeats = np.array([len(set(e[n])) - 1 for n in near])
    # faint objects measure up to 40% smaller than bright stars; cosmic rays are smaller still
    ok = (repeats <= 0) & (c.snr > 5) & (size > 0.55) & (size < 2.5) & (c["round"] > 0.4) & (c.flag < 4)
    halo = xy[(repeats >= 2) & (c.snr > 1500).values]
    if len(halo):
        ok &= cKDTree(halo).query(xy)[0] > 20
    ok = np.asarray(ok)
    P, E, T, S = xy[ok], e[ok], c.mjd.values[ok], c.snr.values[ok]
    where = [np.where(E == k)[0] for k in range(ne)]
    trees = [cKDTree(P[w]) if len(w) else None for w in where]
    need = max(5, int(0.5 * ne))
    found = {}
    for i, j in itertools.product(range(min(4, ne)), range(max(0, ne - 4), ne)):
        if j - i < ne // 2 or trees[i] is None or trees[j] is None:
            continue
        gap = (epochs[j] - epochs[i]) * 24
        pairs = trees[i].query_ball_tree(trees[j], min(VMAX * gap, 1200))
        a = np.repeat(where[i], [len(p) for p in pairs])
        if not len(a):
            continue
        b = where[j][np.concatenate([p for p in pairs if p]).astype(int)]
        v = (P[b] - P[a]) / gap
        hits = np.full((len(a), ne), -1)
        for k in range(ne):
            if trees[k] is None:
                continue
            d, m = trees[k].query(P[a] + v * (epochs[k] - epochs[i]) * 24, distance_upper_bound=TOL)
            good = np.isfinite(d)
            hits[good, k] = where[k][m[good]]
        for row in hits[(hits >= 0).sum(1) >= need]:
            found[tuple(row[row >= 0])] = True
    out, used = [], set()
    for key in sorted(found, key=len, reverse=True):
        if used & set(key):
            continue
        used |= set(key)
        k = list(key)
        mid = T[k].mean()
        t = (T[k] - mid) * 24
        fx, fy = np.polyfit(t, P[k, 0], 1), np.polyfit(t, P[k, 1], 1)
        if np.sqrt(np.mean((np.polyval(fx, t) - P[k, 0]) ** 2 + (np.polyval(fy, t) - P[k, 1]) ** 2)) > 0.8:
            continue
        out.append(dict(ra=(ra0 + fx[1] / 3600 / cosd) % 360, dec=dec0 + fy[1] / 3600, vra=fx[0], vde=fy[0],
                        snr=float(np.median(S[k]) * np.sqrt(len(k))), n=len(k), mjd=mid, source="catalog"))
    return pd.DataFrame(out, columns=cols)
