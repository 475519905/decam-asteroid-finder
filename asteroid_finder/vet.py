"""Is it already known? JPL, the Minor Planet Center, and the MPC's unlinked observations.

A service that does not answer is reported as such. It never counts as "not known".
"""
import datetime as dt
import gzip
import html
import logging
import os
import re
import time

import numpy as np
import pandas as pd
import requests
from astropy.time import Time

from .archive import separation
from .orbit import fit, wrap

log = logging.getLogger(__name__)
SITE = "W84"
KNOWN_ARCSEC = 10.0
KNOWN_RATE = 1.5  # arcsec/hour
ITF_URL = "https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz"
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "decam-asteroid-finder")


def _hms(ra, dec, sep):
    """Sexagesimal RA and Dec, rounded without ever printing 60 seconds."""
    a = round((ra % 360) / 15 * 360000)
    a %= 24 * 360000
    d = round(abs(dec) * 36000)
    sign = "-" if dec < 0 else ""
    return (f"{a // 360000:02d}{sep}{a // 6000 % 60:02d}{sep}{a % 6000 / 100:05.2f}",
            f"{sign}{d // 36000:02d}{sep}{d // 600 % 60:02d}{sep}{d % 600 / 10:04.1f}")


def _get(url, params, tries=3, timeout=300, check=None):
    err = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200 and (check is None or check(r)):
                return r
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(8 * (k + 1))
    log.warning("  no usable answer from %s (%s)", url.split("/")[2], err)
    return None


def _dms(s, hours=False):
    m = re.match(r"\s*([+-]?)(\d+)[: ](\d+)[:' ]\s*([\d.]+)", s)
    v = int(m[2]) + int(m[3]) / 60 + float(m[4]) / 3600
    return (15 if hours else 1) * (-v if m[1] == "-" else v)


def jpl_objects(ra, dec, half, mjd):
    """Every asteroid and comet JPL places in a box, with positions and rates. None if unavailable."""
    a, d = _hms(ra, dec, "-")
    p = {"mpc-code": SITE, "obs-time": f"{Time(mjd, format='mjd').jd:.6f}", "two-pass": "true", "suppress-first-pass": "true",
         "fov-ra-center": a, "fov-dec-center": d,
         "fov-ra-hwidth": f"{half / np.cos(np.radians(dec)):.2f}", "fov-dec-hwidth": f"{half:.2f}"}
    # about a minute for recent images; for images many years old JPL may never finish
    r = _get("https://ssd-api.jpl.nasa.gov/sb_ident.api", p, tries=2, check=lambda r: "fields_second" in r.json() or r.json().get("warning") == "no matching records")
    if r is None:
        return None
    j = r.json()
    out = []
    for row in j.get("data_second_pass", []):
        o = dict(zip(j["fields_second"], row))
        try:
            out.append(dict(name=o["Object name"].strip(), ra=_dms(o["Astrometric RA (hh:mm:ss)"], True),
                            dec=_dms(o["Astrometric Dec (dd mm'ss\")"]), vra=float(o['RA rate ("/h)']),
                            vde=float(o['Dec rate ("/h)']), mag=o.get("Visual magnitude (V)")))
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(out, columns=["name", "ra", "dec", "vra", "vde", "mag"])


def match_jpl(orbit, objects, mjd):
    """Compare a candidate with the JPL list at the same moment: (name or None, look-alikes)."""
    if not len(objects):
        return None, objects.assign(sep=[], dv=[])
    ra, dec = orbit.radec(mjd)
    vx, vy = orbit.rates(mjd)
    o = objects.assign(sep=separation(ra[0], dec[0], objects.ra, objects.dec) * 3600,
                       dv=np.hypot(objects.vra - vx, objects.vde - vy)).sort_values("sep")
    hit = o[(o.sep < KNOWN_ARCSEC) & (o.dv < KNOWN_RATE)]
    return (hit.name.iloc[0] if len(hit) else None), o[o.dv < 2.0]


def _designation(name):
    m = re.match(r"\s*(\d+)\s", name + " ")
    if m and not re.match(r"\s*\d{4} [A-Z]{2}", name):
        return f"{m[1]};"
    m = re.search(r"\(([^)]+)\)", name)
    return f"DES={(m[1] if m else name).strip()};"


def uncertain_match(orbit, near, mjd, limit=12):
    """Could a poorly known object with matching motion really be this one? Uses JPL's 3-sigma errors.

    Returns (name or None, complete) where ``complete`` is False if any check failed.
    """
    complete = True
    ra, dec = orbit.radec(mjd)
    for r in near.head(limit).itertuples():
        p = {"format": "text", "COMMAND": f"'{_designation(r.name)}'", "OBJ_DATA": "NO", "EPHEM_TYPE": "OBSERVER",
             "CENTER": f"'{SITE}'", "TLIST": f"'{Time(mjd, format='mjd').jd:.6f}'", "QUANTITIES": "'1,3,36'", "ANG_FORMAT": "'DEG'"}
        a = _get("https://ssd.jpl.nasa.gov/api/horizons.api", p, tries=2, timeout=60)
        if a is None or "$$SOE" not in a.text:
            complete = False
            continue
        row = a.text.split("$$SOE")[1].split("$$EOE")[0].strip().split("\n")[0].split()[2:]
        v = [x for x in row if re.fullmatch(r"[+-]?\d+(\.\d+)?(E[+-]?\d+)?|n\.a\.", x)]
        if len(v) < 6 or "n.a." in v[:2]:
            complete = False
            continue
        if "n.a." in v[4:6]:  # no error estimate published: closeness is all there is to go on
            if r.sep < 1800:
                return f"{r.name} (orbit uncertainty unknown)", complete
            continue
        dx = wrap(float(v[0]) - ra[0]) * np.cos(np.radians(dec[0])) * 3600
        dy = (float(v[1]) - dec[0]) * 3600
        if (dx / (float(v[4]) * 1.5 + 5)) ** 2 + (dy / (float(v[5]) * 1.5 + 5)) ** 2 < 1:
            return r.name, complete
    return None, complete


def mpchecker(orbit, mjd, radius=3):
    """MPC's own checker. Returns (designation or None, answered)."""
    ra, dec = (float(x[0]) for x in orbit.radec(mjd))
    t = Time(mjd, format="mjd").datetime
    a, d = _hms(ra, dec, " ")
    p = {"year": t.year, "month": f"{t.month:02d}", "day": f"{t.day + (t.hour + t.minute / 60 + t.second / 3600) / 24:.4f}",
         "which": "pos", "ra": a, "decl": d, "TextArea": "", "radius": radius, "limit": "25.0", "oc": SITE, "sort": "d",
         "mot": "h", "tmot": "s", "pdes": "u", "needed": "f", "ps": "n", "type": "p"}
    r = _get("https://minorplanetcenter.net/cgi-bin/mpcheck.cgi", p,
             check=lambda r: "Object designation" in r.text or "No known minor planets" in r.text)
    if r is None:
        return None, False
    for line in html.unescape(re.sub("<[^>]+>", "", r.text)).splitlines():
        m = re.search(r"\d\d \d\d \d\d\.\d\s+[+-]\d\d \d\d \d\d.*?\s([\d.]+)[EW]\s+([\d.]+)[NS]\s", line)
        if m and np.hypot(float(m[1]), float(m[2])) < 0.4:
            return line[:25].strip(), True
    return None, True


def itf_file(max_age_days=7):
    """The MPC's file of reported but unidentified observations (about 130 MB), cached locally."""
    path = os.path.join(CACHE, "itf.txt.gz")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_days * 86400:
        return path
    os.makedirs(CACHE, exist_ok=True)
    try:
        log.info("  downloading the MPC's unlinked observations")
        with requests.get(ITF_URL, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
        os.replace(path + ".part", path)
    except requests.RequestException as e:
        log.warning("  could not fetch the unlinked observations: %s", type(e).__name__)
        return path if os.path.exists(path) else None
    return path


def parse_obs80(line):
    """(tracklet, mjd, ra, dec, station) from one 80-column MPC record, or None."""
    if len(line) < 80 or line[14] in "sv":
        return None
    try:
        day = float(line[23:32])
        mjd = (dt.date(int(line[15:19]), int(line[20:22]), 1) - dt.date(1858, 11, 17)).days + day - 1
        ra = 15 * (int(line[32:34]) + int(line[35:37]) / 60 + float(line[38:44]) / 3600)
        dec = int(line[45:47]) + int(line[48:50]) / 60 + float(line[51:56] or 0) / 3600
    except ValueError:
        return None
    return line[5:12].strip(), mjd, ra, -dec if line[44] == "-" else dec, line[77:80]


def load_itf(path, mjd0, mjd1):
    """Unlinked observations between two dates."""
    a, b = (Time(m, format="mjd").datetime for m in (mjd0, mjd1))
    months, y, m = set(), a.year, a.month
    while (y, m) <= (b.year, b.month):
        months.add(f"{y} {m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    rows = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line[15:22] in months:
                o = parse_obs80(line)
                if o:
                    rows.append(o)
    d = pd.DataFrame(rows, columns=["trk", "mjd", "ra", "dec", "stn"])
    return d[(d.mjd >= mjd0) & (d.mjd <= mjd1)].reset_index(drop=True)


def match_itf(orbit, table, itf, max_rms=0.6):
    """An unlinked tracklet that lies on the same orbit as our measurements, or None."""
    mid = table.mjd.mean()
    cheap = np.arange(np.floor(itf.mjd.min()), itf.mjd.max() + 1, 1.0) if len(itf) else np.array([])
    if not len(cheap):
        return None
    pra, pdec = orbit.radec(cheap)
    k = np.clip(np.round(itf.mjd.values - cheap[0]).astype(int), 0, len(cheap) - 1)
    # the prediction gets worse with time from our own data
    allow = 0.6 + 0.03 * np.abs(itf.mjd.values - mid)
    s = itf[separation(pra[k], pdec[k], itf.ra.values, itf.dec.values) < allow]
    if not len(s):
        return None
    ra, dec = orbit.radec(s.mjd.values)
    s = s.assign(sep=separation(ra, dec, s.ra.values, s.dec.values) * 3600)
    s = s[s.sep < 60 + 3600 * 0.01 * np.abs(s.mjd - mid) ** 1.2]
    for (trk, stn), _ in sorted(s.groupby(["trk", "stn"]).sep.min().items(), key=lambda x: x[1])[:12]:
        g = s[(s.trk == trk) & (s.stn == stn)]
        if len(g) < 2:
            continue
        j = pd.concat([table[["mjd", "ra", "dec"]], g[["mjd", "ra", "dec"]]])
        o = fit(j.mjd, j.ra, j.dec, start=orbit)
        if o is None or o.rms > max_rms or o.elements()["a"] > 60:
            continue
        r, d = o.radec(g.mjd.values)
        # judge the other team's points on their own, so many good points of ours cannot hide a bad match
        if (separation(r, d, g.ra.values, g.dec.values) * 3600).max() < 1.5:
            return f"{trk} ({stn}, {Time(g.mjd.iloc[0], format='mjd').iso[:10]})"
    return None
