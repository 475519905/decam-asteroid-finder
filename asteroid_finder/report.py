"""Output files: summary table, pictures, and a draft MPC report."""
import json
import os
import re

import numpy as np
import pandas as pd
from astropy.time import Time

ADES = """# version=2017
# observatory
! mpcCode W84
# submitter
! name FILL_IN
# observers
! name FILL_IN (principal investigator of the program below)
# measurers
! name FILL_IN
# telescope
! name Blanco 4-m
! design Reflector
! aperture 4.0
! detector CCD
# comment
! line Measurements from public archival DECam images (NOIRLab Astro Data Archive, program {prop}).
! line Positions are from motion-compensated stacks of consecutive exposures; obsTime is the mean exposure mid-time.
trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat|mag|band|notes
"""
BANDS = {"g": "g", "r": "r", "i": "i", "z": "z", "VR": "R"}


def ades(name, table, prop):
    """Draft observation report in ADES format. Names are left for a person to fill in."""
    if not re.fullmatch(r"[A-Za-z0-9]{1,8}", name):
        raise ValueError("a tracklet name has 1 to 8 letters or digits")
    out = ADES.format(prop=prop)
    for r in table.sort_values("mjd").itertuples():
        t = Time(r.mjd, format="mjd", scale="utc").isot[:23] + "Z"
        rms = max(0.1, r.err)
        mag, band = (f"{r.mag:.1f}", BANDS.get(r.band, "")) if np.isfinite(r.mag) and r.band in BANDS else ("", "")
        out += f"{name}|CCD|W84|{t}|{r.ra:.6f}|{r.dec:+.6f}|{rms:.2f}|{rms:.2f}|Gaia2|{mag}|{band}|K\n"
    return out


def picture(path, name, images, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(images), figsize=(2.4 * len(images), 2.8), squeeze=False)
    for ax, (night, img) in zip(axes[0], images.items()):
        ax.set_xticks([])
        ax.set_yticks([])
        g = table[table.night == night]
        ax.set_title(f"{night}\nSNR {np.sqrt((g.snr**2).sum()):.0f}" if len(g) else f"{night}\nnot seen", fontsize=8)
        if img is not None:
            m = np.median(img)
            sd = 1.4826 * np.median(np.abs(img - m)) or 1
            ax.imshow(img, cmap="gray", origin="lower", vmin=m - 2 * sd, vmax=m + 8 * sd)
    fig.suptitle(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


ORDER = ["unmatched", "unchecked", "possible", "reported", "known", "rejected"]
MEANING = {
    "unmatched": "not found in any catalogue checked",
    "unchecked": "a catalogue did not answer; run `asteroid-finder check` again",
    "possible": "may be a known object with a poorly known orbit",
    "reported": "someone already reported it to the MPC, but it has no designation yet",
    "known": "a catalogued object",
    "rejected": "not recovered clearly enough in the images; most likely noise",
}


def write(folder, info, cands):
    """candidates.json (everything), candidates.csv (one row each), summary.md."""
    cands.sort(key=lambda c: (ORDER.index(c["status"]), -c["nights"], c["rms"]))
    with open(os.path.join(folder, "candidates.json"), "w") as f:
        json.dump(dict(info=info, candidates=cands), f, indent=1, default=float)
    cols = ["name", "status", "match", "nights", "snr", "rms", "mag", "a", "e", "i", "r", "ra", "dec", "mjd"]
    t = pd.DataFrame([{k: c.get(k) for k in cols} for c in cands], columns=cols)
    t.round(5).to_csv(os.path.join(folder, "candidates.csv"), index=False)
    n = t.status.value_counts()
    md = [f"# RA {info['ra']:.4f}, Dec {info['dec']:+.4f}, radius {info['radius']}°", "",
          f"Nights: {', '.join(info['nights'])}. Programs: {info['proposals']}.", ""]
    md += [f"- **{s}**: {n.get(s, 0)} ({MEANING[s]})" for s in ORDER]
    top = t[~t.status.isin(["known", "rejected"])]
    if len(top):
        md += ["", "| name | status | match | nights | SNR | rms \" | mag | a | e | i |", "|" + "---|" * 10]
        for r in top.itertuples():
            md.append(f"| {r.name} | {r.status} | {r.match or ''} | {r.nights} | {r.snr:.0f} | {r.rms:.2f} | {'?' if np.isnan(r.mag) else format(r.mag, '.1f')} "
                      f"| {r.a:.2f} | {r.e:.2f} | {r.i:.1f} |")
        md += ["", "`unmatched` is not the same as discovered. Look at the pictures, and read \"Before you report anything\" "
               "in the README."]
    with open(os.path.join(folder, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    return t
