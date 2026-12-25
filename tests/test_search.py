"""Plant an object in fake images and check that the search finds it."""
import numpy as np
import pytest

from asteroid_finder import images, pipeline
from conftest import DEC, RA, T0, write_sky


def recovered(tmp_path, orbit, method, flux, nights=4, box=None):
    d = tmp_path / "img"
    d.mkdir()
    sky = images.load(write_sky(d, orbit, flux, nights=nights))
    return pipeline.analyse(sky, RA, DEC, 0.2, str(tmp_path), method=method, device="cpu", box=box, online=False)


def close(c, orbit):
    r, d = orbit.radec(c["mjd"])
    return np.hypot(c["ra"] - r[0], c["dec"] - d[0]) * 3600 < 0.3


def test_catalog_finds_a_bright_object(tmp_path, orbit):
    c = recovered(tmp_path, orbit, "catalog", 1200)
    good = [x for x in c if x["status"] != "rejected"]
    assert len(good) == 1 and good[0]["nights"] == 4 and close(good[0], orbit)


def test_stack_finds_an_object_too_faint_for_single_exposures(tmp_path, orbit, monkeypatch):
    pytest.importorskip("torch")
    from asteroid_finder import stack

    monkeypatch.setattr(stack, "TILE", 400)
    vx, vy = orbit.rates(T0 + 1.5)
    box = (vx - 3, vx + 3, vy - 3, vy + 3)  # a small range, to keep the test short
    c = recovered(tmp_path, orbit, "stack", 290, box=box)
    good = [x for x in c if x["status"] != "rejected"]
    assert len(good) == 1 and good[0]["nights"] == 4 and close(good[0], orbit)
    assert good[0]["mag"] == pytest.approx(30 - 2.5 * np.log10(290), abs=0.3)


def test_empty_sky_gives_nothing(tmp_path, orbit):
    assert not [x for x in recovered(tmp_path, orbit, "catalog", 0) if x["status"] != "rejected"]


def test_star_residue_does_not_raise_the_noise():
    torch = pytest.importorskip("torch")
    from asteroid_finder import stack

    cube = torch.randn(2, 600, 600, generator=torch.Generator().manual_seed(0))
    cube[1][torch.rand(600, 600, generator=torch.Generator().manual_seed(1)) < 0.02] = 60.0
    cube[:, :, :100] = 0  # no data here
    a, b = stack._noise(cube)
    assert a == pytest.approx(1, abs=0.03) and b == pytest.approx(1, abs=0.06)


def test_cosmic_rays_are_removed_and_stars_are_kept():
    torch = pytest.importorskip("torch")
    from asteroid_finder import stack

    d = 1000 + 10 * torch.randn(200, 200, generator=torch.Generator().manual_seed(0))
    y, x = torch.meshgrid(torch.arange(200.0), torch.arange(200.0), indexing="ij")
    star = 400 * torch.exp(-((x - 50) ** 2 + (y - 50) ** 2) / 2 / 1.4**2)  # 0.87 arcsec seeing, very sharp for DECam
    d += star
    d[120:122, 80:130] += 500  # a track two pixels wide
    c = stack.clean(d)
    assert (c[48:53, 48:53] - 1000).sum() == pytest.approx(float(star[48:53, 48:53].sum()), rel=0.05)
    assert (c[119:123, 80:130] - 1000).mean() < 10
