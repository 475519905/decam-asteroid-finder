import gzip

import numpy as np
import pandas as pd
import pytest

from asteroid_finder import archive, cli, report, vet


def test_angles():
    assert cli.ra_("01:00:00") == pytest.approx(15.0)
    assert cli.ra_("26") == 26
    assert cli.dec_("-00:30:00") == -0.5
    assert cli.dec_("-1.3") == -1.3
    for bad in ("400", "abc"):
        with pytest.raises(Exception):
            cli.ra_(bad)


def test_sexagesimal_never_shows_sixty():
    assert vet._hms(359.999999999, -0.99999999, "-") == ("00-00-00.00", "-01-00-00.0")
    assert vet._hms(15.234497, 1.603243, " ") == ("01 00 56.28", "01 36 11.7")
    assert vet._hms(15.0, -0.01, " ")[1] == "-00 00 36.0"
    assert vet._dms("-00 30'36.0\"") == pytest.approx(-0.51)
    assert vet._dms("+19 51'34.0\"") == pytest.approx(19.859444, abs=1e-5)


def test_separation_across_zero():
    assert archive.separation(359.9, 0, 0.1, 0) == pytest.approx(0.2)


def exposures(nights, per_night=10, filt="r"):
    t = [pd.Timestamp(n, tz="UTC") + pd.Timedelta(minutes=15 * k) for n in nights for k in range(per_night)]
    return pd.DataFrame(dict(md5sum=[str(i) for i in range(len(t))], caldat=[n for n in nights for _ in range(per_night)],
                             filt=filt, t=t, proposal="P"))


def test_windows_need_three_close_nights():
    assert not len(archive.windows(exposures(["2021-10-01", "2021-10-02", "2021-11-02"])))
    w = archive.windows(exposures(["2021-10-01", "2021-10-02", "2021-10-05", "2021-11-02"]))
    assert len(w) == 1 and w.nights[0] == ["2021-10-01", "2021-10-02", "2021-10-05"]
    s = archive.select(exposures(w.nights[0]).assign(ra_center=15.0, dec_center=1.5), w.iloc[0], 15, 1.5, 0.3, max_frames=6)
    assert s.groupby("night").size().tolist() == [6, 6, 6]
    assert not len(archive.windows(pd.DataFrame()))


# made-up tracklet names and positions, real column layout
LINE = "     TeSt001  C2021 10 13.12345 01 00 56.280+01 36 11.70         23.4 r      W84"


def test_obs80():
    trk, mjd, ra, dec, stn = vet.parse_obs80(LINE)
    assert (trk, stn) == ("TeSt001", "W84")
    assert mjd == pytest.approx(59500.12345)
    assert ra == pytest.approx(15.2345) and dec == pytest.approx(1.60325)
    assert vet.parse_obs80("short") is None


def obs80(trk, mjd, ra, dec):
    from astropy.time import Time

    t = Time(mjd, format="mjd").iso
    day = int(t[8:10]) + mjd % 1
    h = ra / 15
    m = (h % 1) * 60
    d = abs(dec)
    dm = (d % 1) * 60
    s = f"     {trk:<7}  C{t[:4]} {t[5:7]} {day:08.5f} {int(h):02d} {int(m):02d} {m % 1 * 60:06.3f}" \
        f"{'-' if dec < 0 else '+'}{int(d):02d} {int(dm):02d} {dm % 1 * 60:05.2f}         23.4 r      W84"
    assert len(s) == 80
    return s


def test_itf_match_is_found_and_a_bystander_is_not(tmp_path, orbit):
    t = np.concatenate([59500.1 + d + np.arange(3) / 24 for d in range(4)])
    ra, dec = orbit.radec(t)
    table = pd.DataFrame(dict(mjd=t, ra=ra, dec=dec))
    later = 59530.1 + np.arange(3) / 24
    r, d = orbit.radec(later)
    same = [obs80("Same001", *x) for x in zip(later, r, d)]
    other = [obs80("Else001", *x) for x in zip(later, r + 0.05 + np.arange(3) * 0.004, d)]
    for lines, expect in ((same + other, "Same001"), (other, None)):
        p = tmp_path / "itf.gz"
        p.write_bytes(gzip.compress("\n".join(lines).encode()))
        hit = vet.match_itf(orbit, table, vet.load_itf(p, 59450, 59590))
        assert (hit or "").split(" ")[0] == (expect or "")


def test_a_silent_service_is_not_a_new_object(monkeypatch, orbit):
    from asteroid_finder import pipeline

    monkeypatch.setattr(vet, "_get", lambda *a, **k: None)
    t = pd.DataFrame(dict(mjd=[59500.1, 59501.1], ra=15.0, dec=1.5, night=["a", "b"], snr=9.0, mag=23.0))
    c = pipeline._entry(1, orbit, t, "unchecked")
    assert vet.jpl_objects(15, 1.5, 1, 59500) is None
    c = pipeline.identify(c, None, False, None, 59500.5)
    assert c["status"] == "unchecked" and "JPL" in c["match"] and "ITF" in c["match"]


def test_ades():
    t = pd.DataFrame([dict(mjd=59500.117441, ra=15.2344976, dec=-1.6032437, err=0.05, mag=23.31, band="r")])
    s = report.ades("ABC001", t, "2015A-0001")
    assert s.splitlines()[-1] == "ABC001|CCD|W84|2021-10-13T02:49:06.902Z|15.234498|-1.603244|0.10|0.10|Gaia2|23.3|r|K"
    assert "FILL_IN" in s
    with pytest.raises(ValueError):
        report.ades("too long a name", t, "x")


def test_jpl_designations():
    assert vet._designation("19880 (2247 T-1)") == "19880;"
    assert vet._designation("29432 Williamscott (1997 GP34)") == "29432;"
    assert vet._designation("(2021 RE234)") == "DES=2021 RE234;"
    assert vet._designation("2021 RE234") == "DES=2021 RE234;"


def test_only_chips_near_the_patch_are_chosen():
    layout = {1: (0.0, 0.9), 2: (0.0, 0.0), 3: (0.6, 0.0)}
    row = next(pd.DataFrame([dict(ra_center=359.9, dec_center=60.0, cra=0.0, cdec=60.0)]).itertuples())
    assert archive.chips(row, layout, 0.1) == [2]
    row = next(pd.DataFrame([dict(ra_center=359.9, dec_center=60.0, cra=1.1, cdec=60.0)]).itertuples())
    assert archive.chips(row, layout, 0.1) == [3]


def test_cleaning_up_leaves_other_files_alone(tmp_path):
    from asteroid_finder import pipeline

    (tmp_path / "ours.fits").write_text("x")
    (tmp_path / "holiday.jpg").write_text("x")
    pipeline._remove([str(tmp_path / "ours.fits")], str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["holiday.jpg"]


def test_chip_positions_from_a_real_header():
    heads = [{}, {"NAXIS1": 2046, "NAXIS2": 4094, "CRPIX1": 13422.2, "CRPIX2": 6306.333, "CD1_1": -8.99e-08,
                  "CD1_2": 7.285771588517e-05, "CD2_1": -7.285941079046e-05, "CD2_2": -8.39e-08}]
    east, north = archive.offsets(heads)[1]
    # CENRA1, CENDEC1 of the same chip: 25.66698, 0.8809988, pointing 25.97646, -0.0233897
    assert east == pytest.approx(25.66698 - 25.97646, abs=0.01)
    assert north == pytest.approx(0.8809988 + 0.0233897, abs=0.01)
    with pytest.raises(ValueError):
        archive.offsets([{}, {}])
