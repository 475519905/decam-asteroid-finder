import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from asteroid_finder.orbit import GM, OBLIQUITY, Orbit, observer, to_tt, unit

RA, DEC, T0 = 15.0, 1.5, 59500.2
PIX = 0.263


def make_orbit(dist=1.9, ra=RA, dec=DEC, t0=T0 + 1.5, inc=8.0):
    """A near-circular main-belt orbit passing through a given direction."""
    x = observer(t0) + dist * unit(ra, dec)
    r = np.linalg.norm(x)
    pole = np.array([0, -np.sin(OBLIQUITY), np.cos(OBLIQUITY)])
    east = np.cross(pole, x / r)
    east /= np.linalg.norm(east)
    north = np.cross(x / r, east)
    v = np.sqrt(GM / r) * 1.03 * (np.cos(np.radians(inc)) * east + np.sin(np.radians(inc)) * north)
    return Orbit(np.r_[x, v], to_tt(t0)[0])


@pytest.fixture
def orbit():
    return make_orbit()


def write_sky(folder, orbit, flux, nights=4, frames=8, n=1000, seed=3):
    """Fake exposures: stars that stay put and one object that moves."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-10:11, -10:11]
    rows = []
    for k in range(nights):
        # follow the object from night to night so that one small chip is enough
        (cra,), (cdec,) = orbit.radec(T0 + k + 0.05)
        sra, sdec = cra + rng.uniform(-0.05, 0.05, 60), cdec + rng.uniform(-0.05, 0.05, 60)
        sflux = 10 ** rng.uniform(2.5, 4.5, 60)
        sflux[:4] = 3e5  # very bright: their left-over light must not hide the object
        for j in range(frames):
            mjd = T0 + k + j * 0.4 / 24
            w = WCS(naxis=2)
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            w.wcs.crval = [cra, cdec]
            w.wcs.crpix = [n / 2 + rng.uniform(-9, 9), n / 2 + rng.uniform(-9, 9)]
            w.wcs.cd = np.array([[0, PIX], [-PIX, 0]]) / 3600  # DECam chips are rotated by 90 degrees
            img = rng.normal(1000, 10, (n, n))
            ora, odec = orbit.radec(mjd)
            for r, d, f in zip(np.r_[sra, ora], np.r_[sdec, odec], np.r_[sflux, flux]):
                x, y = (float(v) for v in w.all_world2pix(r, d, 0))
                i, h = int(round(x)), int(round(y))
                if 10 <= i < n - 10 and 10 <= h < n - 10:
                    s = 1.3 / PIX / 2.355
                    psf = np.exp(-((xx - x + i) ** 2 + (yy - y + h) ** 2) / 2 / s**2) / (2 * np.pi * s**2)
                    img[h - 10:h + 11, i - 10:i + 11] += f * psf
            p = fits.PrimaryHDU()
            p.header.update({"EXPTIME": 90.0, "MJD-OBS": mjd - 45 / 86400, "MAGZERO": 30.0, "FILTER": "r DECam"})
            path = str(folder / f"{k}_{j}.fits")
            fits.HDUList([p, fits.ImageHDU(img.astype(np.float32), w.to_header())]).writeto(path)
            rows.append(dict(path=path, md5sum=f"{k}_{j}", night=f"2021-10-{13 + k}"))
    return pd.DataFrame(rows)
