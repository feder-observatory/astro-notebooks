import astropy.units as u
import matplotlib
import numpy as np
import pytest
from astropy.table import Table

from astro_notebooks.combine_nights import combine_nights, plot_measurements
from astro_notebooks.lightcurve_viewer import (
    EXCLUSIONS_SUFFIX,
    FITTED_TIMES_SUFFIX,
    MEASUREMENTS_SUFFIX,
)
from astro_notebooks.lightcurve_viewer import LightCurveViewer, night_label
from tests.test_lightcurve_viewer import click_night, make_measurement_table, night_viewer, point_text

# So that drawing a plot does not need a screen.
matplotlib.use("Agg")


def save_night(home, date, rows, suffix=MEASUREMENTS_SUFFIX, stem="photometry"):
    """
    Write, in the folder of the night ``date`` of the object folder ``home``,
    a table as the viewer saves it: one row per (star, passband, bjd, mag_cal)
    of ``rows``. Returns the path of the file.
    """
    night = home / f"{date}-calibrated"
    night.mkdir(exist_ok=True)
    table = Table(rows=rows, names=("star_id", "passband", "bjd", "mag_cal"), units={"mag_cal": u.mag})
    table["night"] = date
    path = night / f"{stem}-{date}{suffix}"
    table.write(path, format="ascii.ecsv")
    return path


@pytest.fixture
def home(tmp_path):
    """An empty folder of an object, named ``sn-2026``."""
    folder = tmp_path / "sn-2026"
    folder.mkdir()
    return folder


def test_measurements_of_all_nights_go_in_one_file(home):
    """
    The rows saved in every night folder are written to one file in the
    object folder, named after it, sorted by star, passband and time, with
    their units and the folder each row came from.
    """
    save_night(home, "2026-11-14", [(1, "V", 2461359.6, 15.5), (1, "B", 2461359.7, 16.0)])
    save_night(home, "2026-11-13", [(2, "B", 2461358.6, 13.0), (1, "B", 2461358.7, 15.9)])
    _, written = combine_nights(home)
    assert written == [home / "sn-2026-night-measurements.ecsv"]
    combined = Table.read(written[0], format="ascii.ecsv")
    assert list(combined["mag_cal"]) == [15.9, 16.0, 15.5, 13.0]
    assert combined["mag_cal"].unit == u.mag
    assert list(combined["folder"]) == [f"2026-11-{day}-calibrated" for day in (13, 14, 14, 13)]


def test_night_is_a_number_as_in_a_photometry_file(home):
    """
    The combined tables have the night as stellarphot writes it, a whole
    number that the viewer labels with the date, and the date itself as text
    in ``night_date``.
    """
    save_night(home, "2026-11-13", [(1, "V", 2461358.6, 15.5)])
    save_night(home, "2026-11-14", [(1, "V", 2461359.6, 15.6)], suffix=FITTED_TIMES_SUFFIX)
    for path in combine_nights(home)[1]:
        combined = Table.read(path, format="ascii.ecsv")
        assert combined["night"].dtype.kind == "i"
        assert [night_label(night) for night in combined["night"]] == list(combined["night_date"])


def test_status_says_what_each_night_still_needs(home):
    """
    A night with images only still needs photometry; one with a photometry
    file but nothing saved still needs a measurement; one with something
    saved needs nothing. The files the viewer writes do not count as
    photometry, and a hidden folder is not a night.
    """
    for name in ("2026-11-12-calibrated", "2026-11-13-calibrated", ".ipynb_checkpoints"):
        (home / name).mkdir()
    for image in ("a.fit", "b.fit"):
        (home / "2026-11-12-calibrated" / image).touch()
    (home / "2026-11-12-calibrated" / ("photometry" + EXCLUSIONS_SUFFIX)).touch()
    (home / "2026-11-13-calibrated" / "photometry.ecsv").touch()
    save_night(home, "2026-11-14", [(1, "V", 2461359.6, 15.5), (1, "B", 2461359.7, 16.0)])
    (home / "2026-11-14-calibrated" / "photometry-transformed.ecsv").touch()
    status, _ = combine_nights(home)
    assert list(status["folder"]) == ["2026-11-12-calibrated", "2026-11-13-calibrated", "2026-11-14-calibrated"]
    assert list(status["images"]) == [2, 0, 0]
    assert list(status["photometry_files"]) == ["", "photometry.ecsv", "photometry-transformed.ecsv"]
    assert list(status["measurements"]) == [0, 0, 2]
    assert list(status["passbands"]) == ["", "", "B V"]
    assert list(status["still_needs"]) == ["photometry", "a saved measurement or time", ""]


def test_fitted_times_are_combined_too(home):
    """Saved fitted times go in a file of their own and count as something saved."""
    save_night(home, "2026-11-14", [(1, "V", 2461359.6, 15.5)], suffix=FITTED_TIMES_SUFFIX)
    status, written = combine_nights(home)
    assert written == [home / "sn-2026-fitted-times.ecsv"]
    assert len(Table.read(written[0], format="ascii.ecsv")) == 1
    assert (status["measurements"][0], status["fitted_times"][0], status["still_needs"][0]) == (0, 1, "")


def test_file_that_is_not_a_saved_table_is_named_and_left_out(home):
    """
    A saved file that is damaged, that has other columns, or whose columns
    are of another type than those of the nights before it, is named in the
    status and left out; the other nights are still combined.
    """
    save_night(home, "2026-11-13", [(1, "V", 2461358.6, 15.5)])
    save_night(home, "2026-11-14", [(1, "V", 2461359.6, 15.6)]).write_text("not a table")
    Table({"a": [1]}).write(save_night(home, "2026-11-15", []), format="ascii.ecsv", overwrite=True)
    save_night(home, "2026-11-16", [("one", "V", 2461361.6, 15.7)])
    status, written = combine_nights(home)
    assert list(Table.read(written[0], format="ascii.ecsv")["mag_cal"]) == [15.5]
    assert list(status["measurements"]) == [1, 0, 0, 0]
    assert list(status["still_needs"]) == [""] + [
        f"photometry; could not read photometry-2026-11-{day}-night-measurements.ecsv" for day in (14, 15, 16)
    ]


def test_nothing_saved_writes_no_file(home):
    """With no night folders, or none with anything saved, no file is written."""
    assert combine_nights(home)[1] == []
    (home / "2026-11-13-calibrated").mkdir()
    status, written = combine_nights(home)
    assert written == [] and len(status) == 1
    assert [path.name for path in home.iterdir()] == ["2026-11-13-calibrated"]


def test_what_the_viewer_saves_is_combined(home):
    """A measurement saved with the viewer's own button is found and combined."""
    night = home / "2023-02-25-calibrated"
    night.mkdir()
    make_measurement_table().write(night / "photometry.ecsv")
    viewer = night_viewer(night / "photometry.ecsv")
    click_night(viewer)
    viewer.save_measurement.click()
    status, written = combine_nights(home)
    (row,) = Table.read(written[0], format="ascii.ecsv")
    assert (row["star_id"], row["passband"], row["night_date"]) == (1, "V", "2023-02-25")
    assert (status["photometry_files"][0], status["still_needs"][0]) == ("photometry.ecsv", "")


def test_combined_file_opens_in_the_light_curve_viewer(home):
    """
    The combined measurements are read by the viewer as a photometry file:
    the saved night is one point, with its error bar, for the calibrated and
    the instrumental magnitude alike (12.4 and 15.4, the averages of the
    four images of star 1 in V).
    """
    night = home / "2023-02-25-calibrated"
    night.mkdir()
    make_measurement_table().write(night / "photometry.ecsv")
    saver = night_viewer(night / "photometry.ecsv")
    click_night(saver)
    saver.save_measurement.click()
    viewer = LightCurveViewer(combine_nights(home)[1][0])
    viewer.whole_night.value = True
    assert [night_label(key) for key in viewer._night_keys] == ["2023-02-25"]
    for quantity, value in (("Calibrated magnitude", "12.4000 ±"), ("Instrumental magnitude", "15.4000 ±")):
        viewer.quantity.value = quantity
        click_night(viewer)
        assert f"{quantity} = {value}" in point_text(viewer)


def test_plot_has_a_panel_for_each_star_and_a_series_for_each_passband():
    """
    The plot of the combined measurements has one panel per star, each with
    the calibrated magnitudes of each passband as a series of its own
    (B always in the same blue), brighter at the top, and leaves out a
    measurement whose calibrated magnitude or time is missing: NaN, or
    blank as a column that one night's file lacks is after stacking. The
    date axis says what the times are: barycentric, in TDB, not UTC.
    """
    measurements = Table(
        rows=[
            (1, "B", 2461358.6, 16.0, 0.02),
            (1, "B", 2461359.6, 16.2, 0.03),
            (1, "V", 2461358.7, 15.5, 0.01),
            (1, "V", 2461359.7, np.nan, np.nan),
            (1, "V", np.nan, 15.6, 0.01),
            (1, "V", 2461360.7, 15.7, 0.01),
            (2, "B", 2461358.6, 13.0, 0.01),
        ],
        names=("star_id", "passband", "bjd", "mag_cal", "mag_cal_error"),
        masked=True,
    )
    measurements["mag_cal"].mask[5] = True
    figure = plot_measurements(measurements)
    first, second = figure.axes
    assert [text.get_text() for text in first.get_legend().get_texts()] == ["B", "V"]
    assert [list(line.get_ydata()) for line in first.lines if line.get_marker() != "None"][:2] == [[16.0, 16.2], [15.5]]
    assert first.lines[0].get_color() == second.lines[0].get_color() == "#257de0"
    assert [text.get_text() for text in second.get_legend().get_texts()] == ["B"]
    low, high = first.get_ylim()
    assert low > high
    assert first.lines[0].get_linestyle() == "-"
    assert first.get_xlabel() == second.get_xlabel() == "Date (barycentric, TDB)"


def test_plot_with_a_panel_for_each_passband():
    """
    With ``separate_passbands`` there is a row of panels for each passband
    and a column for each star, one series in each. The panels of a star
    all span the same magnitudes, brighter at the top, and every panel the
    same dates; a series is joined by a line in order of time.
    """
    measurements = Table(
        rows=[
            (1, "V", 2461359.7, 15.9, 0.01),
            (1, "V", 2461358.7, 15.5, 0.01),
            (1, "B", 2461358.6, 16.0, 0.02),
            (1, "B", 2461361.6, 17.2, 0.03),
            (2, "B", 2461358.6, 13.0, 0.01),
        ],
        names=("star_id", "passband", "bjd", "mag_cal", "mag_cal_error"),
    )
    figure = plot_measurements(measurements, separate_passbands=True)
    b_1, b_2, v_1, v_2 = figure.axes
    assert [list(axis.lines[0].get_ydata()) for axis in (b_1, b_2, v_1)] == [[16.0, 17.2], [13.0], [15.5, 15.9]]
    assert list(v_2.lines) == []
    assert b_1.get_ylim() == v_1.get_ylim() and b_1.get_ylim()[0] > 17.2 > 15.5 > b_1.get_ylim()[1]
    assert b_2.get_ylim() != b_1.get_ylim() and b_2.get_ylim()[0] > b_2.get_ylim()[1]
    assert len({axis.get_xlim() for axis in figure.axes}) == 1
    assert (b_1.get_ylabel(), v_1.get_ylabel(), b_1.get_title(), b_2.get_title()) == (
        "B magnitude",
        "V magnitude",
        "Star 1",
        "Star 2",
    )


def test_plot_with_no_calibrated_magnitude_says_so():
    """With no calibrated magnitude saved there is nothing to plot, and the error says so."""
    measurements = Table(
        rows=[(1, "B", 2461358.6, np.nan, np.nan)],
        names=("star_id", "passband", "bjd", "mag_cal", "mag_cal_error"),
    )
    with pytest.raises(ValueError, match="calibrated"):
        plot_measurements(measurements)
