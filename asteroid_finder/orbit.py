"""Two-body orbit propagation and fitting for short arcs.

Sun-only gravity, topocentric observer, light-time corrected. Good to well
below 0.1 arcsec over arcs of a few weeks, which is all the pipeline needs.
"""
from functools import lru_cache

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers
from scipy.optimize import least_squares

iers.conf.auto_max_age = None  # do not fail when the Earth-orientation table is old

GM = 2.959122082855911e-4  # AU^3 / day^2
C = 173.1446326846693  # AU / day
OBLIQUITY = np.radians(23.4392911)
SITE = EarthLocation.from_geodetic(-70.81489 * u.deg, -30.16606 * u.deg, 2215 * u.m)  # CTIO, MPC code W84


@lru_cache(maxsize=200_000)
def _observer(mjd):
    t = Time(mjd, format="mjd", scale="utc")
    earth = get_body_barycentric("earth", t).xyz.to_value(u.AU)
    sun = get_body_barycentric("sun", t).xyz.to_value(u.AU)
    site = SITE.get_gcrs_posvel(t)[0].xyz.to_value(u.AU)
    return earth + site - sun


def observer(mjd):
    """Heliocentric position (AU, equatorial J2000) of the telescope at UTC MJD(s)."""
    if np.ndim(mjd) == 0:
        return _observer(float(mjd))
    return np.array([_observer(float(m)) for m in mjd])


@lru_cache(maxsize=4096)
def _tt_offset(day):
    t = Time(day, format="mjd", scale="utc")
    return t.tt.mjd - t.mjd


def to_tt(mjd):
    mjd = np.atleast_1d(np.asarray(mjd, float))
    return mjd + np.array([_tt_offset(int(m)) for m in mjd])


def _stumpff(z):
    c = np.full(z.shape, 0.5)
    s = np.full(z.shape, 1 / 6)
    p, n = z > 1e-8, z < -1e-8
    q = np.sqrt(z[p])
    c[p], s[p] = (1 - np.cos(q)) / z[p], (q - np.sin(q)) / q**3
    q = np.sqrt(-z[n])
    c[n], s[n] = (np.cosh(q) - 1) / -z[n], (np.sinh(q) - q) / q**3
    return c, s


def propagate(state, dt):
    """Positions of a heliocentric state (x, v) after each time step in ``dt`` days."""
    dt = np.atleast_1d(np.asarray(dt, float))
    r0, v0 = state[:3], state[3:]
    R = np.linalg.norm(r0)
    alpha = 2 / R - v0 @ v0 / GM
    k, vr = np.sqrt(GM), r0 @ v0 / R
    chi = k * alpha * dt if alpha > 0 else k * dt / R
    for _ in range(40):
        c, s = _stumpff(alpha * chi**2)
        f = R * vr / k * chi**2 * c + (1 - alpha * R) * chi**3 * s + R * chi - k * dt
        df = R * vr / k * chi * (1 - alpha * chi**2 * s) + (1 - alpha * R) * chi**2 * c + R
        step = f / df
        chi = chi - step
        if not np.all(np.isfinite(step)):
            raise ValueError("orbit cannot be propagated")
        if np.all(np.abs(step) < 1e-11):
            break
    c, s = _stumpff(alpha * chi**2)
    return (1 - chi**2 / R * c)[:, None] * r0 + (dt - chi**3 / k * s)[:, None] * v0


class Orbit:
    """A fitted orbit: heliocentric equatorial state at ``epoch`` (TT MJD)."""

    def __init__(self, state, epoch, rms=np.nan):
        self.state, self.epoch, self.rms = np.asarray(state, float), float(epoch), float(rms)

    def radec(self, mjd):
        """Apparent-direction (astrometric) RA, Dec in degrees at UTC MJD(s)."""
        mjd = np.atleast_1d(np.asarray(mjd, float))
        return _radec(self.state, self.epoch, to_tt(mjd), observer(mjd))

    def rates(self, mjd):
        """Sky motion (RA*cosDec, Dec) in arcsec/hour at one UTC MJD."""
        h = 0.5 / 24
        ra, dec = self.radec([mjd - h, mjd + h])
        return float(wrap(ra[1] - ra[0]) * np.cos(np.radians(dec.mean())) * 3600), float((dec[1] - dec[0]) * 3600)

    def elements(self):
        r, v = self.state[:3], self.state[3:]
        R = np.linalg.norm(r)
        energy = v @ v / 2 - GM / R
        h = np.cross(r, v)
        e = np.linalg.norm(np.cross(v, h) / GM - r / R)
        hz = h[2] * np.cos(OBLIQUITY) - h[1] * np.sin(OBLIQUITY)
        return dict(
            a=float(-GM / 2 / energy) if energy < 0 else np.inf,
            e=float(e),
            i=float(np.degrees(np.arccos(np.clip(hz / np.linalg.norm(h), -1, 1)))),
            r=float(R),
        )


def wrap(deg):
    """Wrap an angle difference to -180..180 degrees."""
    return (np.asarray(deg) + 180) % 360 - 180


def _radec(state, epoch, tt, obs):
    t = tt
    for _ in range(2):
        d = propagate(state, t - epoch) - obs
        t = tt - np.linalg.norm(d, axis=1) / C
    d = propagate(state, t - epoch) - obs
    d /= np.linalg.norm(d, axis=1)[:, None]
    return np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360, np.degrees(np.arcsin(d[:, 2]))


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def fit(mjd, ra, dec, start=None):
    """Least-squares orbit through astrometry. Returns an Orbit, or None if nothing converges."""
    mjd, ra, dec = (np.asarray(x, float) for x in (mjd, ra, dec))
    tt, obs, cosd = to_tt(mjd), observer(mjd), np.cos(np.radians(dec))
    epoch = tt.mean()

    def residuals(x):
        r, d = _radec(x, epoch, tt, obs)
        return np.r_[wrap(r - ra) * cosd, d - dec] * 3600

    if start is not None:
        shifted = np.r_[propagate(start.state, epoch - start.epoch)[0], _velocity(start, epoch)]
        guesses = [shifted]
    else:
        i0, i1 = int(np.argmin(mjd)), int(np.argmax(mjd))
        u0, u1 = unit(ra[i0], dec[i0]), unit(ra[i1], dec[i1])
        guesses = []
        for dist in (1.8, 1.2, 2.6, 4.2, 0.8, 3.3, 0.4):
            p0, p1 = obs[i0] + dist * u0, obs[i1] + dist * u1
            v = (p1 - p0) / (tt[i1] - tt[i0])
            guesses.append(np.r_[p0 + v * (epoch - tt[i0]), v])
    best = None
    for x in guesses:
        try:
            s = least_squares(residuals, x, x_scale=np.r_[[0.1] * 3, [1e-3] * 3], max_nfev=60)
        except (ValueError, FloatingPointError):
            continue
        rms = np.sqrt(np.mean(s.fun**2))
        if not np.isfinite(rms):
            continue
        settled = best is not None and abs(rms - best.rms) < 0.01 * best.rms + 1e-3
        if best is None or rms < best.rms:
            best = Orbit(s.x, epoch, rms)
        if settled or best.rms < 0.1:  # two starts agree, or the fit is as good as the data
            break
    return best


def _velocity(orbit, epoch):
    h = 0.01
    p = propagate(orbit.state, np.array([-h, h]) + epoch - orbit.epoch)
    return (p[1] - p[0]) / (2 * h)


def velocity_box(ra, dec, mjd, rmin=2.0, rmax=5.5, margin=2.0):
    """Range of sky motions expected for main-belt to Trojan orbits in one direction.

    Returns (ra_min, ra_max, dec_min, dec_max) in arcsec/hour, RA already times cos(dec).
    """
    rng = np.random.default_rng(1)
    n = 20_000
    los, O = unit(ra, dec), observer(mjd)
    Ov = (observer(mjd + 0.05) - observer(mjd - 0.05)) / 0.1
    r = rng.uniform(rmin, rmax, n)
    b = O @ los
    disc = b * b - (O @ O - r**2)
    rho = -b + np.sqrt(np.clip(disc, 0, None))
    X = O + rho[:, None] * los
    rad = X / r[:, None]
    pole = np.array([0, -np.sin(OBLIQUITY), np.cos(OBLIQUITY)])
    inc, node = np.radians(rng.rayleigh(8.0, n)), rng.uniform(0, 2 * np.pi, n)  # like the real main belt
    e1 = np.array([1.0, 0, 0])
    e2 = np.cross(pole, e1)
    h = np.cos(inc)[:, None] * pole + np.sin(inc)[:, None] * (np.cos(node)[:, None] * e1 + np.sin(node)[:, None] * e2)
    t = np.cross(h, rad)
    t /= np.linalg.norm(t, axis=1)[:, None]
    e, nu = np.clip(rng.rayleigh(0.11, n), 0, 0.35), rng.uniform(0, 2 * np.pi, n)
    p = r * (1 + e * np.cos(nu))
    V = np.sqrt(GM / p)[:, None] * ((e * np.sin(nu))[:, None] * rad + (1 + e * np.cos(nu))[:, None] * t) - Ov
    east = np.array([-np.sin(np.radians(ra)), np.cos(np.radians(ra)), 0])
    north = np.cross(los, east)
    k = np.degrees(1 / rho) * 3600 / 24
    vx, vy = V @ east * k, V @ north * k
    ok = (disc > 0) & (rho > 0.3)
    x0, x1 = np.percentile(vx[ok], [1, 99])
    y0, y1 = np.percentile(vy[ok], [1, 99])
    return float(x0 - margin), float(x1 + margin), float(y0 - margin), float(y1 + margin)


def patch_centres(ra, dec, mjds):
    """Where to look on each night.

    Main-belt asteroids drift by about a quarter of a degree per day, together. The patch
    follows that common drift, so that the same objects are in it on every night. The
    position asked for holds at the middle of the date range.
    """
    mid = float(np.mean(mjds))
    x0, x1, y0, y1 = velocity_box(ra, dec, mid)
    hours = (np.asarray(mjds, float) - mid) * 24
    d = np.clip(dec + (y0 + y1) / 2 * hours / 3600, -90, 90)
    return [(float(a), float(b)) for a, b in zip((ra + (x0 + x1) / 2 * hours / 3600 / np.cos(np.radians(d))) % 360, d)]
