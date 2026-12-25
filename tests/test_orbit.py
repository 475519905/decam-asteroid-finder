import numpy as np

from asteroid_finder.orbit import GM, Orbit, fit, patch_centres, propagate, velocity_box, wrap


def test_circular_orbit_closes():
    x = np.array([2.0, 0, 0, 0, np.sqrt(GM / 2), 0])
    period = 2 * np.pi * np.sqrt(8 / GM)
    p = propagate(x, [0, period / 4, period / 2, -period / 4])
    assert np.allclose(p, [[2, 0, 0], [0, 2, 0], [-2, 0, 0], [0, -2, 0]], atol=1e-9)


def test_fit_recovers_an_orbit(orbit):
    t = np.concatenate([59500.1 + d + np.arange(4) / 24 for d in (0, 1, 2, 3)])
    ra, dec = orbit.radec(t)
    noise = np.random.default_rng(0).normal(0, 0.05 / 3600, (2, len(t)))
    o = fit(t, ra + noise[0], dec + noise[1])
    assert o.rms < 0.1
    r2, d2 = o.radec([59500.0, 59506.0])
    r1, d1 = orbit.radec([59500.0, 59506.0])
    assert np.abs(np.r_[r2 - r1, d2 - d1]).max() * 3600 < 5


def test_noise_is_not_an_orbit():
    t = 59500 + np.arange(4.0)
    ra = 15 + np.array([0, 0.2, -0.1, 0.3])
    o = fit(t, ra, np.zeros(4))
    assert o is None or o.rms > 5


def test_elements(orbit):
    e = orbit.elements()
    assert 2.5 < e["a"] < 3.6 and e["e"] < 0.15 and e["i"] < 25


def test_velocity_box_covers_the_main_belt(orbit):
    x0, x1, y0, y1 = velocity_box(15, 1.5, 59501.7)
    vx, vy = orbit.rates(59501.7)
    assert x0 < vx < x1 and y0 < vy < y1
    assert x1 - x0 < 60 and y1 - y0 < 60  # small enough to search
    assert x0 < -30 and x1 > -16  # inner belt to Trojans, near opposition


def test_wrap():
    assert np.allclose(wrap([359, -181, 10]), [-1, 179, 10])


def test_fit_across_zero_ra(orbit):
    from conftest import make_orbit

    o = make_orbit(ra=0.02, dec=-1.0, t0=59480.0)
    t = np.concatenate([59478.6 + d + np.arange(3) / 24 for d in range(4)])
    ra, dec = o.radec(t)
    assert ra.max() - ra.min() > 300
    assert fit(t, ra, dec).rms < 0.02


def test_patch_follows_the_drift(orbit):
    t = [59500.25, 59501.25, 59502.25, 59503.25]
    c = patch_centres(15, 1.5, t)
    ra, dec = orbit.radec(t)
    assert c[0][0] > 15 > c[-1][0]
    assert max(np.hypot(a - x, b - y) for (a, b), x, y in zip(c, ra, dec)) < 0.2
