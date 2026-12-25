import argparse
import json
import logging
import os
import re
import sys

import pandas as pd

from . import __version__, archive, pipeline, report


def angle(s, hours=False):
    """Degrees from '15.0' or sexagesimal '01:00:00' (RA in hours, Dec in degrees)."""
    if re.fullmatch(r"[+-]?\d+(\.\d*)?", s.strip()):
        return float(s)
    m = re.fullmatch(r"\s*([+-]?)(\d+)[: hd](\d+)(?:[: m'](\d+(?:\.\d*)?))?[s\"]?\s*", s)
    if not m:
        raise argparse.ArgumentTypeError(f"cannot read '{s}' as an angle")
    v = int(m[2]) + int(m[3]) / 60 + float(m[4] or 0) / 3600
    return (15 if hours else 1) * (-v if m[1] == "-" else v)


def ra_(s):
    v = angle(s, True)
    if not 0 <= v <= 360:
        raise argparse.ArgumentTypeError("RA must be between 0 and 360 degrees")
    return v % 360


def dec_(s):
    v = angle(s)
    if not -90 <= v <= 90:
        raise argparse.ArgumentTypeError("Dec must be between -90 and 90 degrees")
    return v


def radius_(s):
    v = float(s)
    if not 0 < v <= 1.5:
        raise argparse.ArgumentTypeError("radius must be between 0 and 1.5 degrees")
    return v


def parser():
    p = argparse.ArgumentParser(prog="asteroid-finder", description="Find asteroids in public DECam archive images.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    area = argparse.ArgumentParser(add_help=False)
    area.add_argument("--ra", type=ra_, required=True, help="degrees, or hours as 01:46:00")
    area.add_argument("--dec", type=dec_, required=True, help="degrees, or -01:20:00 (write --dec=-1.3 for negative values)")
    area.add_argument("--radius", type=radius_, default=0.3, help="degrees (default 0.3)")
    area.add_argument("--start", default="2012-09-01", help="first date, YYYY-MM-DD")
    area.add_argument("--end", help="last date, YYYY-MM-DD")
    area.add_argument("--window", type=int, default=7, help="days within which three nights must fall (default 7)")
    sub.add_parser("fields", parents=[area], help="list usable date ranges for an area, without downloading images")
    r = sub.add_parser("run", parents=[area], help="search an area")
    r.add_argument("--choice", type=int, default=0, help="which date range from `fields` to use (default 0, the best)")
    r.add_argument("--out", default="results", help="output folder")
    r.add_argument("--method", choices=["auto", "stack", "catalog", "both"], default="auto",
                   help="stack finds the faintest objects and wants a GPU; catalog runs on any computer")
    r.add_argument("--max-frames", type=int, default=12, help="exposures per night (default 12)")
    r.add_argument("--max-nights", type=int, default=4, help="nights to use (default 4)")
    r.add_argument("--keep-images", action="store_true", help="do not delete the downloaded images")
    c = sub.add_parser("check", help="repeat the catalogue checks of an earlier run")
    c.add_argument("folder")
    a = sub.add_parser("ades", help="write a draft MPC report for one candidate (nothing is sent)")
    a.add_argument("folder")
    a.add_argument("candidate", help="for example C0007")
    a.add_argument("--trksub", required=True, help="your own name for the object, up to 8 letters or digits")
    return p


def fields(a):
    df = archive.search(a.ra, a.dec, a.radius, a.start, a.end)
    w = archive.windows(df, a.window)
    if not len(w):
        print(f"{len(df)} public exposures here, but no three nights within {a.window} days with at least 6 exposures each.")
        return 1
    print(f"{len(w)} usable date ranges. Pass the number to `run --choice`.\n")
    for i, r in w.head(20).iterrows():
        print(f"{i:3d}  {r.start} to {r.end}  {len(r.nights)} nights, frames {'/'.join(map(str, r.frames))}, "
              f"filters {'/'.join(r.filters)}, {r.proposals}")
    chips = min(61, max(2, 22 * (a.radius + 0.12) ** 2 * 3.14))
    n = sum(min(12, x) for x in sorted(w.frames[0], reverse=True)[:4])
    print(f"\nRange 0 would download roughly {n * chips * archive.CHIP_MB / 1000:.1f} GB.")
    return 0


def draft(a):
    with open(os.path.join(a.folder, "candidates.json")) as f:
        d = json.load(f)
    c = next((c for c in d["candidates"] if c["name"] == a.candidate), None)
    if c is None or not c["astrometry"]:
        print(f"{a.candidate} has no measured positions in {a.folder}", file=sys.stderr)
        return 1
    if c["status"] != "unmatched":
        print(f"warning: {a.candidate} is '{c['status']}' ({c['match']}), not a new object as far as the checks can tell", file=sys.stderr)
    text = report.ades(a.trksub, pd.DataFrame(c["astrometry"]), d["info"]["proposals"])
    path = os.path.join(a.folder, f"{a.trksub}.psv")
    with open(path, "w") as f:
        f.write(text)
    print(f"Draft written to {path}. Fill in the names, and read the README before sending it to anyone.")
    return 0


def main(argv=None):
    a = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        if a.cmd == "fields":
            return fields(a)
        if a.cmd == "ades":
            return draft(a)
        if a.cmd == "check":
            t, folder = pipeline.check(a.folder), a.folder
        else:
            t = pipeline.run(a.ra, a.dec, a.radius, a.start, a.end, a.out, a.method, a.max_frames, a.max_nights, a.window,
                             a.choice, keep_images=a.keep_images)
            folder = a.out
    except (archive.ArchiveError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("\n" + (", ".join(f"{n} {s}" for s, n in t.status.value_counts().items()) or "nothing found"))
    print(f"Details in {os.path.join(folder, 'summary.md')}")
    return 0
