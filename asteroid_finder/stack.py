"""Shift-and-stack ("synthetic tracking") on the GPU.

Every plausible sky motion is tried: the night's frames are shifted to follow it
and added, so an object too faint for any single exposure rises above the noise.
"""
import logging

import numpy as np
import pandas as pd
import sep
import torch
import torch.nn.functional as F
from astropy.wcs import WCS

from .archive import CHIP_RADIUS, separation
from .images import read

log = logging.getLogger(__name__)
BIN = 2
SCALE = 0.263 * BIN  # arcsec per stacked pixel
TILE = 1024
EDGE = 32  # chip pixels cut off on every side, where the detectors glow
SEEING = 1.3  # arcsec, matched-filter width


def tile_wcs(ra, dec, size):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [(size + 1) / 2, (size + 1) / 2]
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    return w


def tiles(ra, dec, radius):
    """Tile centres covering the target circle."""
    step = TILE * SCALE / 3600 * 0.99
    n = max(1, int(np.ceil(2 * radius / step)))
    off = (np.arange(n) - (n - 1) / 2) * step
    out = []
    for y in off:
        for x in off:
            if np.hypot(max(abs(x) - step / 2, 0), max(abs(y) - step / 2, 0)) <= radius:
                d = dec + y
                out.append(((ra + x / np.cos(np.radians(d))) % 360, d))
    return out


def _median5(d):
    """5x5 running median, in strips to save memory."""
    p = F.pad(d[None, None], (2, 2, 2, 2), mode="replicate")[0, 0]
    ny, nx = d.shape
    out = torch.empty_like(d)
    for y in range(0, ny, 512):
        n = min(512, ny - y)
        out[y:y + n] = torch.stack([p[y + j:y + j + n, i:i + nx] for j in range(5) for i in range(5)]).median(0).values
    return out


def clean(d):
    """Remove cosmic rays: spots and tracks much sharper than the atmosphere lets any star be."""
    med = _median5(d)
    sky = d[::7, ::7].median()
    sigma = 1.4826 * (d[::7, ::7] - sky).abs().median()
    over = d - med
    # the flank of a star is steep too, but it has the star's core beside it
    core = F.max_pool2d(med[None, None], 3, 1, 1)[0, 0]
    seed = (over > 5 * sigma) & (over > 2.5 * (core - sky))
    grown = F.max_pool2d(seed[None, None].float(), 5, 1, 2)[0, 0] > 0
    return torch.where(grown & (over > sigma), torch.minimum(med, sky + sigma), d)


def _prepare(chip, dev):
    """Cleaned, binned, sky-subtracted chip in units of its noise."""
    d = read(chip)
    if d is None:
        return None
    sky = np.nanmedian(d[::16, ::16])
    if not np.isfinite(sky):
        return None
    d = np.nan_to_num(d, nan=sky)
    d = d[EDGE:-EDGE, EDGE:-EDGE]
    d = clean(torch.tensor(np.ascontiguousarray(d), device=dev)).cpu().numpy()
    ny, nx = d.shape[0] // BIN, d.shape[1] // BIN
    d = d[:ny * BIN, :nx * BIN].reshape(ny, BIN, nx, BIN).sum((1, 3))
    d = np.ascontiguousarray(d, np.float32)
    try:
        b = sep.Background(d, bw=32, bh=32)
    except Exception:
        return None
    if not b.globalrms > 0:
        return None
    return (d - b.back()) / b.globalrms


def _resample(frame, wcs, size, centre, prepared, dev):
    """One exposure on the tile's pixel grid; zero where there is no data."""
    canvas = torch.zeros((size, size), device=dev)
    half = size * SCALE / 3600 / np.sqrt(2)
    g = np.linspace(0, size - 1, 33)
    gx, gy = np.meshgrid(g, g)
    ra, dec = wcs.all_pix2world(gx, gy, 0)
    for chip in frame.chips:
        if separation(chip.ra, chip.dec, *centre) > half + CHIP_RADIUS:
            continue
        if chip.key not in prepared:
            prepared[chip.key] = _prepare(chip, dev)
        img = prepared[chip.key]
        if img is None:
            continue
        try:
            x, y = chip.wcs.all_world2pix(ra, dec, 0, quiet=True)
        except Exception:  # distortion model has no inverse this far off the chip
            continue
        x, y = (x - EDGE + 0.5) / BIN - 0.5, (y - EDGE + 0.5) / BIN - 0.5
        ny, nx = img.shape
        coarse = np.stack([2 * x / (nx - 1) - 1, 2 * y / (ny - 1) - 1])
        coarse = np.nan_to_num(coarse, nan=9.0, posinf=9.0, neginf=9.0)
        grid = F.interpolate(torch.tensor(coarse[None], dtype=torch.float32, device=dev), size=(size, size),
                             mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
        src = torch.tensor(img, device=dev)[None, None]
        got = F.grid_sample(src, grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        canvas = torch.where(canvas == 0, got, canvas)
    return canvas


def _noise(cube):
    """Sky noise of each frame. Left-over light around stars must not count, or faint objects are lost."""
    n = torch.stack([1.4826 * p[::3, ::3][p[::3, ::3] != 0].abs().median() for p in cube])
    return torch.nan_to_num(n, nan=1.0).clamp(min=1e-6)


def _search_tile(frames, hours, vra, vde, wcs, centre, size, pad, prepared, dev, threshold):
    planes, used = [], []
    for f, h in zip(frames, hours):
        c = _resample(f, wcs, size, centre, prepared, dev)
        core = c[pad:size - pad, pad:size - pad]
        if (core != 0).float().mean() > 0.3:
            planes.append(c)
            used.append(h)
    n = len(planes)
    if n < 5:
        return []
    cube = torch.stack(planes)
    empty = cube == 0
    # static sky: median over frames, with everything near a real source masked
    med = cube.median(0).values
    bright = F.max_pool2d(med[None, None], 9, 1, 4)[0, 0] > 8
    cube = cube - med
    cube[:, bright] = 0
    cube[empty] = 0
    sigma = SEEING / SCALE / 2.355
    k = torch.arange(-7, 8, device=dev, dtype=torch.float32)
    k = torch.exp(-k**2 / 2 / sigma**2)
    k /= k.sum()
    cube = F.conv2d(F.conv2d(cube[:, None], k.view(1, 1, 1, -1), padding=(0, 7)), k.view(1, 1, -1, 1), padding=(7, 0))[:, 0]
    noise = _noise(cube)
    # around stars, changing seeing leaves light that is too low in some frames and too high in others;
    # an asteroid is never too low, so repeated dips mark places not to be trusted
    dips = ((cube < -3 * noise[:, None, None]).sum(0) >= 2).float()
    cube[:, F.max_pool2d(dips[None, None], 7, 1, 3)[0, 0] > 0] = 0
    cube = (cube / noise[:, None, None]).clamp(-4, 4)  # clipping keeps one bad frame from making a peak
    t = size - 2 * pad
    best = torch.full((t, t), -1e9, device=dev)
    which = torch.zeros((t, t), dtype=torch.int32, device=dev)
    vel = [(a, b) for a in vra for b in vde]
    dx = np.round(-np.outer([v[0] for v in vel], used) / SCALE).astype(int)
    dy = np.round(np.outer([v[1] for v in vel], used) / SCALE).astype(int)
    total = torch.empty((t, t), device=dev)
    for v in range(len(vel)):
        total.zero_()
        for i in range(n):
            y0, x0 = pad + dy[v, i], pad + dx[v, i]
            total += cube[i, y0:y0 + t, x0:x0 + t]
        better = total > best
        best = torch.where(better, total, best)
        which.masked_fill_(better, v)
    best /= np.sqrt(n)
    peak = (best == F.max_pool2d(best[None, None], 7, 1, 3)[0, 0]) & (best > threshold)
    ys, xs = (a.cpu().numpy() for a in torch.nonzero(peak, as_tuple=True))
    snr, vi = best[peak].cpu().numpy(), which[peak].cpu().numpy()
    keep = []
    for q in np.argsort(-snr):
        if all((xs[q] - xs[k]) ** 2 + (ys[q] - ys[k]) ** 2 > 64 for k in keep):
            keep.append(q)
    out = []
    for q in keep:
        ra, dec = wcs.all_pix2world(xs[q] + pad, ys[q] + pad, 0)
        out.append(dict(ra=float(ra), dec=float(dec), vra=vel[vi[q]][0], vde=vel[vi[q]][1], snr=float(snr[q]), n=n))
    return out


def search_night(frames, ra, dec, radius, box, threshold=6.5, device=None):
    """All moving-source peaks of one night. ``box`` is a velocity range in arcsec/hour."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mjd = np.array([f.mjd for f in frames])
    mid = float(np.median(mjd))
    hours = (mjd - mid) * 24
    step = float(np.clip(1.6 / max(np.ptp(hours), 0.1), 0.4, 1.5))
    vra, vde = np.arange(box[0], box[1] + step, step), np.arange(box[2], box[3] + step, step)
    fastest = max(abs(vra).max(), abs(vde).max())
    pad = int(np.ceil(fastest * np.abs(hours).max() / SCALE)) + 8
    size = TILE + 2 * pad
    prepared, out, todo = {}, [], tiles(ra, dec, radius)
    log.info("  stacking %d frames, %d velocities, %d tiles on %s", len(frames), len(vra) * len(vde), len(todo), dev)
    with torch.no_grad():
        for centre in todo:
            near = TILE * SCALE / 3600 + CHIP_RADIUS * 2 + pad * SCALE / 3600
            live = {c.key for f in frames for c in f.chips if separation(c.ra, c.dec, *centre) < near}
            prepared = {k: v for k, v in prepared.items() if k in live}
            out += _search_tile(frames, hours, vra, vde, tile_wcs(*centre, size), centre, size, pad, prepared, dev, threshold)
    d = pd.DataFrame(out, columns=["ra", "dec", "vra", "vde", "snr", "n"])
    d["mjd"], d["source"] = mid, "stack"
    return d
