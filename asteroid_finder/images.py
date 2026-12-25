"""Local exposures: chip lookup, reading, cutouts."""
import logging
import warnings
from collections import OrderedDict

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .archive import CHIP_RADIUS, separation

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", module="astropy.wcs")
warnings.filterwarnings("ignore", message=".*datfix.*|.*RADECSYS.*|.*PV.*")
CACHE_CHIPS = 64  # about 2 GB


class Chip:
    def __init__(self, path, index, header):
        self.path, self.index = path, index
        self.wcs = WCS(header)
        self.nx, self.ny = header["NAXIS1"], header["NAXIS2"]
        ra, dec = self.wcs.all_pix2world(self.nx / 2, self.ny / 2, 0)
        self.ra, self.dec = float(ra), float(dec)
        self.key = (path, index)

    def pixel(self, ra, dec):
        """Pixel position, or None when off this chip (or the distortion has no inverse there)."""
        if separation(self.ra, self.dec, ra, dec) > 1.5 * CHIP_RADIUS:
            return None
        try:
            x, y = self.wcs.all_world2pix(ra, dec, 0)
        except Exception:
            return None
        x, y = float(x), float(y)
        return (x, y) if 0 <= x < self.nx and 0 <= y < self.ny else None


class Frame:
    """One exposure, possibly split over several files."""

    def __init__(self, md5, night, paths):
        self.md5, self.night, self.chips = md5, night, []
        for path in paths:
            with fits.open(path) as h:
                p = h[0].header
                self.exptime = float(p["EXPTIME"])
                self.mjd = float(p["MJD-OBS"]) + self.exptime / 2 / 86400
                self.zp = float(p.get("MAGZERO") or np.nan)
                self.filt = str(p.get("FILTER", "?")).split()[0]
                for i, e in enumerate(h):
                    if i and e.header.get("NAXIS") == 2:
                        try:
                            self.chips.append(Chip(path, i, e.header))
                        except Exception as err:
                            log.debug("skipping %s[%d]: %s", path, i, err)


_cache = OrderedDict()


def read(chip):
    """Chip pixels as float32 with bad pixels set to NaN; None if unreadable. Cached."""
    if chip.key in _cache:
        _cache.move_to_end(chip.key)
        return _cache[chip.key]
    try:
        with fits.open(chip.path, memmap=False) as h:
            d = h[chip.index].data.astype(np.float32)
    except Exception as e:
        log.debug("unreadable %s: %s", chip.key, e)
        d = None
    _cache[chip.key] = d
    if len(_cache) > CACHE_CHIPS:
        _cache.popitem(last=False)
    return d


def cutout(frame, ra, dec, half=15):
    """Background-subtracted stamp around a position, with its sub-pixel offset."""
    for chip in frame.chips:
        xy = chip.pixel(ra, dec)
        if xy is None:
            continue
        x, y = xy
        i, j = int(round(x)), int(round(y))
        if i < half or j < half or i + half >= chip.nx or j + half >= chip.ny:
            continue
        d = read(chip)
        if d is None:
            continue
        s = d[j - half:j + half + 1, i - half:i + half + 1].astype(float)
        if np.isfinite(s).mean() < 0.7:
            continue
        return dict(data=s - np.nanmedian(s), dx=x - i, dy=y - j, chip=chip, x=x, y=y)
    return None


def load(files):
    """Frames grouped by night, in time order."""
    nights = {}
    for md5, g in files.groupby("md5sum", sort=False):
        f = Frame(md5, g.night.iloc[0], list(g.path))
        if f.chips:
            nights.setdefault(f.night, []).append(f)
    return {n: sorted(v, key=lambda f: f.mjd) for n, v in sorted(nights.items())}
