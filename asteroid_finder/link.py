"""Join single-night detections into multi-night orbits."""
import itertools
import logging
import os
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .orbit import fit, wrap

log = logging.getLogger(__name__)
MIN_SNR = 7.0
MAX_GAP = 4.6  # days between consecutive nights of a chain
MAX_CHAINS = 10_000
MAX_STEPS = 500_000


def merge(tables):
    """Combine detections of one night, dropping repeats and near-static residuals."""
    tables = [t for t in tables if t is not None and len(t)]
    if not tables:
        return pd.DataFrame(columns=["ra", "dec", "vra", "vde", "snr", "n", "mjd", "source"])
    d = pd.concat(tables, ignore_index=True)
    d = d[(d.snr >= MIN_SNR) & ~((d.vra.abs() < 1.5) & (d.vde.abs() < 1.5))]
    d = d.sort_values("snr", ascending=False).reset_index(drop=True)
    keep = []
    cosd = np.cos(np.radians(d.dec.values))
    for i in range(len(d)):
        k = np.array(keep, int)
        if len(k):
            h = (d.mjd[i] - d.mjd.values[k]) * 24
            x = wrap(d.ra[i] - d.ra.values[k]) * cosd[i] * 3600 - d.vra.values[k] * h
            y = (d.dec[i] - d.dec.values[k]) * 3600 - d.vde.values[k] * h
            if np.any((np.hypot(x, y) < 5) & (np.hypot(d.vra[i] - d.vra.values[k], d.vde[i] - d.vde.values[k]) < 4)):
                continue
        keep.append(i)
    return d.loc[keep].reset_index(drop=True)


def _smooth(rows):
    """Do positions and velocities of a chain agree with one curved path? Cheap check before the orbit fit."""
    t = np.array([r.mjd for r in rows])
    t = t - t.mean()
    dec = np.array([r.dec for r in rows])
    x = wrap(np.array([r.ra for r in rows]) - rows[0].ra) * np.cos(np.radians(dec.mean())) * 3600
    y = (dec - dec[0]) * 3600
    worst = 0
    for z, v in ((x, [r.vra for r in rows]), (y, [r.vde for r in rows])):
        c = np.polyfit(t, z, 2)
        worst = max(worst, np.abs((c[1] + 2 * c[0] * t) / 24 - v).max(), np.abs(np.polyval(c, t) - z).max() / 20)
    return worst < 2.5


def _points(rows):
    """Three points per night along the measured motion, so the fit also sees the velocity."""
    out = []
    for r in rows:
        cosd = np.cos(np.radians(r.dec))
        for h in (-0.6, 0.0, 0.6):
            out.append((r.mjd + h / 24, (r.ra + r.vra * h / 3600 / cosd) % 360, r.dec + r.vde * h / 3600))
    return np.array(sorted(out)).T


def _solve(rows):
    return fit(*_points(rows))


def link(nights, max_rms=1.5, min_nights=3, workers=None):
    """``nights``: {night: table from merge()}. Returns possible objects, most convincing first.

    Each is a dict: chain, orbit, detections. One detection can be in several of them, because a stray
    detection can fit an orbit as well as the right one. Measuring the images decides which is real.
    """
    nights = {n: list(d.itertuples(index=False)) for n, d in nights.items() if len(d)}
    names = sorted(nights)
    if len(names) < min_nights:
        return []
    edges = {}
    for a, b in itertools.combinations(names, 2):
        B = nights[b]
        bra, bdec, bmjd = (np.array([getattr(r, k) for r in B]) for k in ("ra", "dec", "mjd"))
        bvx, bvy = (np.array([getattr(r, k) for r in B]) for k in ("vra", "vde"))
        for i, r in enumerate(nights[a]):
            days = bmjd - r.mjd
            cosd = np.cos(np.radians(r.dec))
            x = wrap(bra - r.ra) * cosd * 3600 - r.vra * days * 24
            y = (bdec - r.dec) * 3600 - r.vde * days * 24
            ok = (days > 0.3) & (days < MAX_GAP) & (np.hypot(x, y) < np.minimum(1200, 250 * days)) \
                & (np.hypot(bvx - r.vra, bvy - r.vde) < 3 + days)
            for j in np.where(ok)[0]:
                edges.setdefault((a, i), []).append((b, int(j)))
    chains, steps = [], 0

    def walk(path):
        nonlocal steps
        steps += 1
        if steps > MAX_STEPS:
            return
        if len(path) >= 3:
            if not _smooth([nights[n][k] for n, k in path]):
                return
            if len(path) >= min_nights:
                chains.append(tuple(path))
        for nxt in edges.get(path[-1], []):
            walk(path + [nxt])

    # brightest first, so that running out of steps costs the least certain ones
    for k in sorted(edges, key=lambda k: -nights[k[0]][k[1]].snr):
        walk([k])
    if steps > MAX_STEPS:
        log.warning("  too many combinations, some were not tried: this area is crowded or the images are poor")
    if len(chains) > MAX_CHAINS:
        log.warning("  %d possible chains, keeping the %d longest", len(chains), MAX_CHAINS)
        chains = sorted(chains, key=len, reverse=True)[:MAX_CHAINS]
    log.info("  %d possible chains, fitting orbits", len(chains))
    if not chains:
        return []
    rows = [[nights[n][k] for n, k in c] for c in chains]
    if len(rows) < 20:
        orbits = [_solve(r) for r in rows]
    else:
        # spawn, not fork: the parent may already hold a CUDA context
        plain = [[_Det(*r) for r in c] for c in rows]
        with get_context("spawn").Pool(workers or os.cpu_count()) as p:
            orbits = p.map(_solve, plain, chunksize=8)
    good = []
    for c, r, o in zip(chains, rows, orbits):
        if o is not None and o.rms < max_rms and 0.5 < o.elements()["a"] < 80:
            good.append(dict(chain=c, orbit=o, detections=r))
    good.sort(key=lambda g: (-len(g["chain"]), g["orbit"].rms))
    return good


class _Det:
    """Picklable detection."""

    def __init__(self, ra, dec, vra, vde, snr, n, mjd, source):
        self.ra, self.dec, self.vra, self.vde, self.snr, self.n, self.mjd, self.source = ra, dec, vra, vde, snr, n, mjd, source
