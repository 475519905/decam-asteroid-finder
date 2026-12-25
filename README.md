# decam-asteroid-finder

[中文说明](README.zh-CN.md) · [Open in Colab](https://colab.research.google.com/github/475519905/decam-asteroid-finder/blob/main/notebooks/asteroid_finder.ipynb)

Give it a patch of sky. It finds public images of that patch from the Dark Energy Camera (a 570-megapixel camera on a 4-metre telescope in Chile), searches them for asteroids, and tells you which ones are already known.

```bash
asteroid-finder run --ra 15.2 --dec 0 --radius 0.2 --out results
```

## Quick start

**In the browser.** Open the [Colab notebook](https://colab.research.google.com/github/475519905/decam-asteroid-finder/blob/main/notebooks/asteroid_finder.ipynb), choose a GPU runtime, type in RA and Dec, and run the cells.

**On your own computer** (Python 3.10 or later):

```bash
pip install "decam-asteroid-finder[gpu] @ git+https://github.com/475519905/decam-asteroid-finder"
```

See what the archive has for your patch. This downloads no images:

```bash
asteroid-finder fields --ra 15.2 --dec 0 --radius 0.2
```

Then search it with `run`. `--choice N` picks one of the listed date ranges; the default is the best one. RA and Dec can be degrees or `01:00:48` / `00:34:12`. Write negative values as `--dec=-1.3`.

### Choosing a patch

- Stay within about 15° of the ecliptic. That is where asteroids are.
- Avoid the Milky Way. Crowded star fields hide faint objects and are slow to process.
- You need at least three nights within a week. `fields` checks this for you.
- Start with a radius of 0.2° to 0.3°. Download size and time grow with the area: 0.2° over four nights was about 2 GB and half an hour on a Colab T4.

### GPU or not

| `--method` | needs | finds |
|---|---|---|
| `stack` | an NVIDIA GPU (a free Colab T4 works) | main-belt to Trojan asteroids too faint to see in any single image |
| `catalog` | any computer | objects visible in single images, including fast ones |
| `both` | a GPU | everything above; the default when a GPU is present |

## What you get

The output folder holds `summary.md`, `candidates.csv`, `candidates.json` (orbits and every measured position), `detections_*.csv` (everything that seemed to move on one night), and a picture of each object that is not already known. Every object gets one status:

| status | meaning |
|---|---|
| `known` | a catalogued asteroid or comet |
| `possible` | may be a known object whose orbit is poorly known |
| `reported` | someone already sent it to the Minor Planet Center (MPC), but it has no designation yet |
| `unmatched` | not in any catalogue checked |
| `unchecked` | a catalogue did not answer. Run `asteroid-finder check results` later |
| `rejected` | not recovered clearly enough when going back to the images; most likely noise |

## Tested on

RA 15.2, Dec 0, radius 0.2° (the example above), four nights in December 2021: 13 known objects, 6 already reported by others, 8 that may be known, 1 rejected as noise, nothing unmatched. Your counts may differ by a few, because the catalogues change.

RA 209.83, Dec −19.42, radius 0.2°, three nights in March 2015: 10 known objects found and identified, 5 candidates rejected as noise, nothing unmatched.

In a third patch, with four nights, JPL lists eight objects that stay inside the circle on at least three of them. All seven brighter than magnitude 22.5 were found and identified. The eighth is fainter and has a poorly known orbit, so it was listed as `possible`.

## How it works

1. **Find data.** Ask the NOIRLab archive for nights within a week of each other, and download only the camera chips that cover the patch. Asteroids drift about a quarter of a degree per day, so the patch moves with them from night to night.
2. **Search each night.** `catalog` detects sources in every image and joins the ones that move in a straight line. `stack` tries every plausible speed and direction: it shifts the images to follow that motion and adds them up, so a faint moving object builds up while stars cancel out.
3. **Link nights.** Combine detections from three or more nights and keep those that fit one orbit around the Sun.
4. **Measure.** Go back to the pixels and measure exact positions on every night. Chance alignments of noise fail here.
5. **Identify.** Compare with JPL's small-body database (including the published position uncertainty of objects with similar motion), the MPC's checker, and the MPC's Isolated Tracklet File of observations nobody has identified yet.

## Before you report anything

**`unmatched` is not the same as "discovered".** Many teams have images they never reported, and no public catalogue can show you those. Only the MPC decides what is a discovery and who gets credit.

- Look at the pictures. A real object is a dot or a short streak in the centre on every night.
- Prefer objects seen on four or more nights. With only three, some false links survive.
- **Archival observations have their own rules.** The MPC asks people who submit measurements from public archives to go through a verification step first. Read the current [MPC documentation](https://docs.minorplanetcenter.net/mpc-ops-docs/) and contact them before you send anything. Do not send bulk or unchecked output: people have to deal with it.
- `asteroid-finder ades results C0007 --trksub ABC001` writes a draft report in the MPC's ADES format, with the names left for you to fill in. This tool never submits anything.

## Limits

- Only Dark Energy Camera data, and only orbits from roughly the main belt to Jupiter's Trojans when stacking. Near-Earth objects are found only if single images show them. Objects beyond Jupiter move too slowly for the search range.
- Orbits come from a few days of data. They are good enough to identify an object, not to predict where it will be next year.
- JPL's area search often gives no answer for images that are many years old. The MPC's checker still identifies known objects there, but the rest stay `unchecked`. Images from the last few years work best.
- Magnitudes are approximate (about 0.2 mag).

## Development

```bash
pip install -e ".[test]"
pytest
```

The tests plant an asteroid in artificial images and check that the search finds it. They need no network.

## Credits

This tool uses data from the [Astro Data Archive](https://astroarchive.noirlab.edu/) at NSF NOIRLab, services of the [Minor Planet Center](https://minorplanetcenter.net/) and [JPL Solar System Dynamics](https://ssd.jpl.nasa.gov/). It is not affiliated with any of them. If you publish results, include the program IDs from `summary.md` and follow [NOIRLab's acknowledgement guidelines](https://noirlab.edu/science/about/scientific-acknowledgments).

MIT licence.
