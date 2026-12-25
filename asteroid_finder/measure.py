"""Go back to the pixels: is the object there on every night, and exactly where?"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, shift
from scipy.optimize import OptimizeWarning, curve_fit
import warnings

from .images import cutout
from .orbit import fit, wrap

HALF = 15
PIXEL = 0.263
_yy, _xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]


def _gauss(_, a, x0, y0, s, b):
    return (a * np.exp(-((_xx - x0) ** 2 + (_yy - y0) ** 2) / 2 / s**2) + b).ravel()


def _stack(frames, orbit):
    """Average of stamps that follow the orbit."""
    ra, dec = orbit.radec([f.mjd for f in frames])
    got = []
    for f, r, d in zip(frames, ra, dec):
        c = cutout(f, r, d, HALF)
        if c is not None:
            img = shift(np.nan_to_num(c["data"]), (-c["dy"], -c["dx"]), order=1)
            # frames can differ in depth: bring them to a common zero point
            scale = 10 ** (0.4 * (30 - f.zp)) if np.isfinite(f.zp) else 1.0
            got.append((f, img * scale, c))
    return got


def _centroid(got, reach):
    """Fit a round source within ``reach`` pixels of the expected place."""
    img = np.median([g[1] for g in got], 0) if len(got) >= 7 else np.mean([g[1] for g in got], 0)
    near = np.where(np.hypot(_xx, _yy) <= reach, gaussian_filter(img, 1.8), -np.inf)
    y0, x0 = np.unravel_index(int(np.argmax(near)), img.shape)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            p, cov = curve_fit(_gauss, None, img.ravel(), p0=[max(img[y0, x0], 1e-3), x0 - HALF, y0 - HALF, 1.8, 0], maxfev=3000)
    except (RuntimeError, ValueError):
        return None
    a, x0, y0, s, _ = p
    s = abs(s)
    noise = np.std(img - _gauss(None, *p).reshape(img.shape))
    snr = a * np.sqrt(np.pi) * s / noise if noise > 0 else 0
    if not (a > 0 and np.hypot(x0, y0) < reach + 1 and 0.7 < s < 4):
        return None
    err = float(np.hypot(*np.sqrt(np.diag(cov)[1:3]))) * PIXEL
    return dict(x=x0, y=y0, snr=float(snr), err=err, flux=a * 2 * np.pi * s**2)


def _night(frames, orbit, group, night, reach):
    rows = []
    parts = max(2 if len(frames) >= 6 else 1, round(len(frames) / group))
    for idx in np.array_split(np.arange(len(frames)), parts):
        got = _stack([frames[i] for i in idx], orbit)
        if len(got) < 3:
            continue
        c = _centroid(got, reach)
        if c is None or c["snr"] < 5:
            continue
        # express the measured offset as a sky position at the mean time
        mjd = float(np.mean([g[0].mjd for g in got]))
        ref = got[len(got) // 2]
        w, x, y = ref[2]["chip"].wcs, ref[2]["x"], ref[2]["y"]
        r0, d0 = w.all_pix2world(x, y, 0)
        r1, d1 = w.all_pix2world(x + c["x"], y + c["y"], 0)
        ra, dec = orbit.radec(mjd)
        zp = 30.0 if all(np.isfinite(g[0].zp) for g in got) else np.nan
        rows.append(dict(night=night, mjd=mjd, ra=float((ra[0] + r1 - r0) % 360), dec=float(dec[0] + d1 - d0), n=len(got),
                         snr=round(c["snr"], 1), err=max(c["err"], 0.05), mag=float(zp - 2.5 * np.log10(c["flux"])),
                         band=ref[0].filt))
    return rows


COLUMNS = ["night", "mjd", "ra", "dec", "n", "snr", "err", "mag", "band"]


def measure(orbit, nights, group=5):
    """Astrometry from short stacks on every night. Returns (orbit, table) or (None, table)."""
    t = pd.DataFrame(columns=COLUMNS)
    # the first orbit can be a few pixels off; once it is corrected, look only at the expected place
    for reach in (7, 3, 2):
        rows = [r for n, frames in nights.items() for r in _night(frames, orbit, group, n, reach)]
        t = pd.DataFrame(rows, columns=COLUMNS)
        # any three positions fit some orbit, so three prove nothing
        if t.night.nunique() < 3 or len(t) < 4:
            return None, t
        new = fit(t.mjd, t.ra, t.dec, start=orbit)
        if new is None or new.rms > 1.0:
            new = fit(t.mjd, t.ra, t.dec)
        if new is None:
            return None, t
        res = _residuals(new, t)
        if len(t) > 6 and (res > 4 * max(np.median(res), 0.05)).any():
            keep = t[res <= 4 * max(np.median(res), 0.05)]
            if keep.night.nunique() >= 3 and len(keep) >= 4:
                t = keep.reset_index(drop=True)
                new = fit(t.mjd, t.ra, t.dec, start=new) or new
        orbit = new
    t["res"] = _residuals(orbit, t).round(3)
    return orbit, t


def _residuals(orbit, t):
    ra, dec = orbit.radec(t.mjd.values)
    return np.hypot(wrap(t.ra.values - ra) * np.cos(np.radians(dec)), t.dec.values - dec) * 3600


def stamps(orbit, nights):
    """One motion-following stack per night, for the eye."""
    out = {}
    for n, frames in nights.items():
        got = _stack(frames, orbit)
        out[n] = np.mean([g[1] for g in got], 0) if len(got) >= 3 else None
    return out
