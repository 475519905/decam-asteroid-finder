"""The whole search, from a patch of sky to a vetted candidate list."""
import glob
import json
import logging
import os
import time
from collections import Counter

import numpy as np
import pandas as pd

from . import archive, catalog, images, link, measure, report, vet
from .orbit import Orbit, patch_centres, velocity_box

log = logging.getLogger(__name__)
ITF_DAYS = 90
MAX_TRIES = 3  # failed orbits one detection may take part in before it is given up


def search_images(nights, centres, radius, method="both", device=None, box=None, out=None):
    """Find objects on three or more nights. ``nights`` comes from images.load(), ``centres`` is {night: (ra, dec)}."""
    found = {}
    for night, frames in nights.items():
        if len(frames) < 5:
            log.info("%s: only %d frames, used for checking but not for searching", night, len(frames))
            continue
        t0, tables = time.time(), []
        if method in ("catalog", "both"):
            tables.append(catalog.tracklets(catalog.detect(frames)))
        if method in ("stack", "both"):
            from . import stack  # torch is only needed here

            b = box or velocity_box(*centres[night], frames[len(frames) // 2].mjd)
            tables.append(stack.search_night(frames, *centres[night], radius, b, device=device))
        found[night] = link.merge(tables)
        if out:
            found[night].to_csv(os.path.join(out, f"detections_{night}.csv"), index=False)
        log.info("%s: %d moving detections in %.0f s", night, len(found[night]), time.time() - t0)
    return link.link(found)


def _entry(k, orbit, table, status, match=None):
    mid = float(table.mjd.mean()) if len(table) else orbit.epoch
    ra, dec = orbit.radec(mid)
    e = orbit.elements()
    return dict(name=f"C{k:04d}", status=status, match=match, nights=int(table.night.nunique()),
                snr=float(np.sqrt((table.snr.astype(float) ** 2).sum())), rms=float(orbit.rms),
                mag=float(table.mag.median()) if len(table) else np.nan,
                **e, ra=float(ra[0]), dec=float(dec[0]), mjd=mid,
                orbit=dict(state=list(map(float, orbit.state)), epoch=orbit.epoch, rms=orbit.rms),
                astrometry=table.to_dict("records"))


def identify(c, near, jpl_ok, itf, mid):
    """Fill in status and match for a measured candidate."""
    orbit = Orbit(c["orbit"]["state"], c["orbit"]["epoch"], c["orbit"]["rms"])
    table = pd.DataFrame(c["astrometry"])
    missing = [] if jpl_ok else ["JPL"]
    if jpl_ok:
        name, complete = vet.uncertain_match(orbit, near, mid)
        if name:
            c.update(status="possible", match=name)
            return c
        if not complete:
            missing.append("JPL Horizons")
    name, ok = vet.mpchecker(orbit, float(table.mjd.iloc[len(table) // 2]))
    if name:
        c.update(status="known", match=name)
        return c
    if not ok:
        missing.append("MPChecker")
    if itf is None:
        missing.append("ITF")
    else:
        trk = vet.match_itf(orbit, table, itf)
        if trk:
            c.update(status="reported", match=trk)
            return c
    c.update(status="unchecked" if missing else "unmatched", match="no answer: " + ", ".join(missing) if missing else None)
    return c


def _load_itf(mjds):
    path = vet.itf_file()
    return None if path is None else vet.load_itf(path, min(mjds) - ITF_DAYS, max(mjds) + ITF_DAYS)


def run(ra, dec, radius=0.3, start="2012-09-01", end=None, out="results", method="auto", max_frames=12, max_nights=4,
        window=7, choice=0, device=None, keep_images=False, box=None):
    """Search one patch of sky. Returns the candidate table."""
    if method == "auto":
        method = "both" if _has_gpu() else "catalog"
        log.info("method: %s", method)
    os.makedirs(out, exist_ok=True)
    df = archive.search(ra, dec, radius, start, end)
    w = archive.windows(df, window)
    if not len(w):
        raise archive.ArchiveError("no three nights within a week with enough public exposures here; "
                                   "try `asteroid-finder fields` with a larger radius or another area")
    if not 0 <= choice < len(w):
        raise archive.ArchiveError(f"there are only {len(w)} date ranges here")
    win = w.iloc[choice]
    log.info("using %s to %s, %s frames per night, %s", win.start, win.end, "/".join(map(str, win.frames)), win.proposals)
    sel = archive.select(df, win, ra, dec, radius, max_frames, max_nights)
    centres = {r.night: (r.cra, r.cdec) for r in sel.itertuples()}
    folder = os.path.join(out, "images")
    files = archive.download(sel, radius, folder)
    nights = images.load(files)
    info = dict(ra=ra, dec=dec, radius=radius, nights=list(nights), proposals=win.proposals, method=method)
    for old in glob.glob(os.path.join(glob.escape(out), "C[0-9][0-9][0-9][0-9].png")):
        os.remove(old)  # pictures of an earlier run into the same folder
    cands = analyse(nights, ra, dec, radius, out, method=method, device=device, box=box, centres=centres)
    t = report.write(out, info, cands)
    if not keep_images:
        _remove(files.path, folder)
    return t


def _remove(paths, folder):
    """Delete what we downloaded and nothing else that may be in the folder."""
    for p in paths:
        os.remove(p)
    if not os.listdir(folder):
        os.rmdir(folder)


def _same(a, b, mjd):
    """Do two orbits put the object in the same place?"""
    p, q = a.radec(mjd), b.radec(mjd)
    return archive.separation(p[0][0], p[1][0], q[0][0], q[1][0]) * 3600 < 3


def analyse(nights, ra, dec, radius, out, method="both", device=None, box=None, online=True, centres=None):
    """Search, measure and identify. ``online=False`` skips every catalogue lookup."""
    if centres is None:
        centres = dict(zip(nights, patch_centres(ra, dec, [f[len(f) // 2].mjd for f in nights.values()])))
    chains = search_images(nights, centres, radius, method, device, box, out)
    log.info("%d possible multi-night orbits", len(chains))
    if not chains:
        return []
    mid = float(np.median([f.mjd for v in nights.values() for f in v]))
    # one JPL query covers the whole area; the margin catches known objects with drifting predictions
    if online:
        log.info("asking JPL for the known objects in this area")
    objects = vet.jpl_objects(ra, dec, radius + 0.8, mid) if online else None
    cands, left, failed, used, tries = [], [], [], set(), Counter()
    empty = pd.DataFrame(columns=measure.COLUMNS)
    log.info("measuring the images")
    for c in chains:
        dets = set(c["chain"])
        if used & dets:
            continue
        if objects is not None:
            name, _ = vet.match_jpl(c["orbit"], objects, mid)
            if name:
                used |= dets
                e = _entry(len(cands) + 1, c["orbit"], empty, "known", name)
                e.update(nights=len(dets), snr=float(np.sqrt(sum(d.snr**2 for d in c["detections"]))))
                cands.append(e)
                continue
        if max(tries[d] for d in dets) >= MAX_TRIES:
            continue
        orbit, table = measure.measure(c["orbit"], nights)
        # an accidental line-up of noise does not give sub-arcsecond positions on every night
        if orbit is None or orbit.rms > 0.4:
            tries.update(dets)
            failed.append((dets, orbit or c["orbit"], table))
            continue
        used |= dets
        e = _entry(len(cands) + 1, orbit, table, "unchecked", "not checked")
        # the same object reached through another set of detections
        if any(_same(orbit, o, mid) for _, o in left):
            continue
        left.append((e, orbit))
        cands.append(e)
    for dets, orbit, table in failed:
        if not used & dets:  # none of it turned out to be part of something real
            used |= dets
            cands.append(_entry(len(cands) + 1, orbit, table, "rejected"))
    log.info("%d match known objects, %d others are real enough to check", sum(c["status"] == "known" for c in cands), len(left))
    itf = _load_itf([f.mjd for v in nights.values() for f in v]) if online and left else None
    for e, orbit in left:
        if online:
            near = None
            if objects is not None:
                name, near = vet.match_jpl(orbit, objects, mid)
                if name:
                    e.update(status="known", match=name)
                    continue
            identify(e, near, objects is not None, itf, mid)
        table = pd.DataFrame(e["astrometry"])
        if e["status"] != "known":
            report.picture(os.path.join(out, f"{e['name']}.png"), f"{e['name']}  {e['status']}", measure.stamps(orbit, nights), table)
        log.info("  %s: %s %s", e["name"], e["status"], e["match"] or "")
    return cands


def check(folder):
    """Repeat the catalogue checks for an earlier run, without the images."""
    with open(os.path.join(folder, "candidates.json")) as f:
        d = json.load(f)
    todo = [c for c in d["candidates"] if c["status"] in ("unmatched", "unchecked", "possible", "reported")]
    if todo:
        info = d["info"]
        mid = float(np.median([c["mjd"] for c in todo]))
        objects = vet.jpl_objects(info["ra"], info["dec"], info["radius"] + 0.8, mid)
        itf = _load_itf([a["mjd"] for c in todo for a in c["astrometry"]])
        for c in todo:
            near = None
            if objects is not None:
                name, near = vet.match_jpl(Orbit(**c["orbit"]), objects, mid)
                if name:
                    c.update(status="known", match=name)
                    continue
            identify(c, near, objects is not None, itf, mid)
    return report.write(folder, d["info"], d["candidates"])


def _has_gpu():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False
