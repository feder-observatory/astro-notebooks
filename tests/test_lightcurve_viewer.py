import itertools
import re
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time
from astropy.table import MaskedColumn, QTable, Table, vstack

from astro_notebooks.lightcurve_viewer import (
    CUTOUT_SIZE,
    CUTOUT_ZOOM,
    OFF_IMAGE_COLOR,
    cutout_png,
    read_cutout,
    ALL_NIGHTS,
    BJD_OFFSET,
    MARKERS,
    PLOT_MARGIN,
    PLOT_MARGIN_TOP_WITH_UTC,
    SCATTER_BAND_OPACITY,
    LightCurveViewer,
    available_quantities,
    fit_extremum,
    bin_points,
    bin_spread,
    night_measurement,
    user_name,
    default_stars,
    night_keys,
    night_label,
    night_options,
    observatory_longitude,
    png_file_name,
    quantity_values,
    round_ticks,
    star_options,
    utc_ticks,
    x_axis_values,
    _tick_label_key,
)

# TDB is ahead of UTC by this many days at the dates in these tests:
# 32.184 s between TDB and TAI, and 37 leap seconds between TAI and UTC.
TDB_MINUS_UTC = 69.184 / 86400

# How closely, in days, a tick has to match a time worked out with
# TDB_MINUS_UTC. TDB also wanders from that by up to 1.7 ms over a year, so
# this is 4 ms: far finer than anything that can be read off the axis.
TICK_TOLERANCE = 5e-8

COLUMNS = [
    "star_id",
    "passband",
    "bjd",
    "airmass",
    "mag_inst",
    "mag_error",
    "relative_flux",
    "relative_flux_error",
    "mag_cal",
    "mag_cal_error",
]
N_POINTS = 6


def make_table(drop=()):
    rng = np.random.default_rng(3)
    rows = []
    # V has stars 1, 2, 3; R has stars 2, 3, 4
    for passband, stars in (("V", (1, 2, 3)), ("R", (2, 3, 4))):
        for star in stars:
            for k in range(N_POINTS):
                bjd = 2459910.0 + k * 0.01 + (0.5 if passband == "R" else 0)
                rows.append(
                    (
                        star,
                        passband,
                        bjd,
                        1.2 + 0.01 * k,
                        15.0 + rng.normal(0, 0.1),
                        0.01,
                        1.0 + rng.normal(0, 0.02),
                        0.02,
                        16.0 + rng.normal(0, 0.1),
                        0.03,
                    )
                )
    table = QTable(rows=rows, names=COLUMNS)
    # a few NaNs
    table["mag_inst"][0] = np.nan  # star 1, V
    table["relative_flux"][1] = np.nan  # star 1, V
    table.remove_columns(list(drop))
    return table


@pytest.fixture
def table():
    return make_table()


@pytest.fixture
def source_list():
    return Table(
        {
            "star_id": [1, 2, 3],
            "marker name": ["VSX", "APASS comparison", "TESS Targets"],
        }
    )


def n_marks(viewer, kind):
    return sum(type(m).__name__ == kind for m in viewer.figure.marks)


def test_instrumental_values_and_errors(table):
    values, errors = quantity_values(table, "Instrumental magnitude")
    np.testing.assert_allclose(values, table["mag_inst"], equal_nan=True)
    np.testing.assert_allclose(errors, 0.01)


def test_relative_flux_scaled_to_median_one_per_star(table):
    values, errors = quantity_values(table, "Relative flux")
    flux = np.asarray(table["relative_flux"], dtype=float)
    raw_errors = np.asarray(table["relative_flux_error"], dtype=float)
    for star in (1, 2, 3, 4):
        rows = np.asarray(table["star_id"]) == star
        median = np.nanmedian(flux[rows])
        assert np.nanmedian(values[rows]) == pytest.approx(1.0)
        np.testing.assert_allclose(values[rows], flux[rows] / median, equal_nan=True)
        np.testing.assert_allclose(errors[rows], raw_errors[rows] / median)
    # the NaN point stays NaN
    assert np.isnan(values[1])


def test_relative_flux_scaling_is_per_star():
    t = QTable(
        {
            "star_id": [1, 1, 1, 2, 2, 2],
            "relative_flux": [2.0, 4.0, 8.0, 0.1, 0.2, 0.4],
            "relative_flux_error": [0.2, 0.2, 0.2, 0.01, 0.01, 0.01],
        }
    )
    values, errors = quantity_values(t, "Relative flux")
    np.testing.assert_allclose(values, [0.5, 1, 2, 0.5, 1, 2])
    np.testing.assert_allclose(errors, [0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    # differential magnitude is zero at the median of each star
    mags, mag_errors = quantity_values(t, "Differential magnitude")
    np.testing.assert_allclose(mags, [0.75257499, 0, -0.75257499] * 2, atol=1e-6)
    # 2.5 / ln(10) * (error / flux) does not depend on the scaling
    np.testing.assert_allclose(
        mag_errors, 2.5 / np.log(10) * 0.1 / np.array([1, 2, 4] * 2)
    )


def test_relative_flux_scaling_skips_bad_medians():
    t = QTable(
        {
            "star_id": [1, 1, 2, 2],
            "relative_flux": [np.nan, np.nan, -1.0, -3.0],
        }
    )
    values, errors = quantity_values(t, "Relative flux")
    np.testing.assert_allclose(values, [np.nan, np.nan, -1.0, -3.0])
    assert errors is None


def test_calibrated_values_and_errors(table):
    values, errors = quantity_values(table, "Calibrated magnitude")
    np.testing.assert_allclose(values, table["mag_cal"])
    np.testing.assert_allclose(errors, 0.03)


def test_differential_magnitude_by_hand():
    t = QTable(
        {"relative_flux": [1.0, 0.5, 2.0], "relative_flux_error": [0.1, 0.1, 0.1]}
    )
    values, errors = quantity_values(t, "Differential magnitude")
    np.testing.assert_allclose(values, [0.0, 0.75257498916, -0.75257498916])
    # 2.5 / ln(10) * 0.1 / flux
    np.testing.assert_allclose(
        errors, [0.10857362, 0.21714724, 0.05428681], rtol=1e-6
    )


def test_missing_error_column_gives_none(table):
    t = make_table(drop=["mag_error"])
    values, errors = quantity_values(t, "Instrumental magnitude")
    assert errors is None
    assert len(values) == len(t)


def test_all_quantities_available(table):
    available, missing = available_quantities(table)
    assert available == [
        "Instrumental magnitude",
        "Relative flux",
        "Differential magnitude",
        "Calibrated magnitude",
    ]
    assert missing == {}


def test_quantities_left_out_when_columns_missing():
    t = make_table(drop=["mag_cal", "relative_flux"])
    available, missing = available_quantities(t)
    assert available == ["Instrumental magnitude"]
    assert missing == {
        "Relative flux": "relative_flux",
        "Differential magnitude": "relative_flux",
        "Calibrated magnitude": "mag_cal",
    }


def test_x_axis_choices(table):
    values, label = x_axis_values(table, "BJD")
    # 2457000 is what TESS subtracts.
    np.testing.assert_allclose(values, np.asarray(table["bjd"]) - 2457000, rtol=1e-12)
    assert label == "BJD \u2212 2457000"

    hours, label = x_axis_values(table, "Hours since first image")
    assert hours.min() == 0
    np.testing.assert_allclose(hours[1], 0.01 * 24)
    assert "Hours" in label

    airmass, label = x_axis_values(table, "Airmass")
    np.testing.assert_allclose(airmass, table["airmass"])
    assert label == "Airmass"


def test_hours_uses_reference_bjd(table):
    hours, _ = x_axis_values(table, "Hours since first image", reference_bjd=2459909.0)
    np.testing.assert_allclose(hours[0], 24.0)


def test_star_options_labels(table, source_list):
    options = star_options(table, source_list)
    assert options == [
        ("  1 VSX", 1),
        ("  2 APASS comparison", 2),
        ("  3 TESS Targets", 3),
        ("  4", 4),
    ]


def test_star_options_without_source_list(table):
    assert [s for _, s in star_options(table)] == [1, 2, 3, 4]
    assert star_options(table)[0][0] == "  1"


def test_default_stars(table, source_list):
    options = star_options(table, source_list)
    # only the TESS target: VSX can mark dozens of stars in a field
    assert default_stars(options, source_list) == (3,)
    # no marker of interest: first star
    other = Table({"star_id": [1, 2], "marker name": ["a", "b"]})
    assert default_stars(star_options(table, other), other) == (1,)
    assert default_stars([], None) == ()


def test_viewer_defaults(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    assert viewer.passband.value == "R"  # first of sorted
    assert viewer.stars.value == (3,)
    viewer.passband.value = "V"
    assert [s for _, s in viewer.stars.options] == [1, 2, 3]


def test_viewer_default_selection_is_marked_star(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    # R opens with stars 2, 3, 4; only star 3 is marked, and star 2 (the
    # first option) must not be chosen instead.
    assert viewer.stars.options[0][1] == 2
    assert viewer.stars.value == (3,)
    assert n_marks(viewer, "Scatter") == 1


def test_scatter_per_star_with_labels(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1, 2, 3)
    scatters = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"]
    assert len(scatters) == 3
    assert [s.labels[0] for s in scatters] == [
        "  1 VSX",
        "  2 APASS comparison",
        "  3 TESS Targets",
    ]
    assert len({s.colors[0] for s in scatters}) == 3
    assert all(s.display_legend for s in scatters)


def test_passband_change_keeps_overlap(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1, 2)
    viewer.passband.value = "R"
    assert [s for _, s in viewer.stars.options] == [2, 3, 4]
    assert viewer.stars.value == (2,)
    assert n_marks(viewer, "Scatter") == 1


def test_passband_change_with_no_overlap(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1,)
    viewer.passband.value = "R"
    # none of the old selection is in R, so the default is chosen
    assert viewer.stars.value == (3,)
    assert n_marks(viewer, "Scatter") == 1


def test_offset_applied_per_star(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (2, 3)
    # (quantity, sign): magnitudes are plotted with a reversed y axis, so
    # moving up on the screen means smaller values.
    for quantity, sign in (
        ("Calibrated magnitude", -1),
        ("Instrumental magnitude", -1),
        ("Relative flux", 1),
    ):
        viewer.offset.value = 0
        viewer.quantity.value = quantity
        before = [
            m.y.copy() for m in viewer.figure.marks if type(m).__name__ == "Scatter"
        ]
        viewer.offset.value = 0.5
        after = [m.y for m in viewer.figure.marks if type(m).__name__ == "Scatter"]
        for i, (b, a) in enumerate(zip(before, after)):
            np.testing.assert_allclose(a - b, sign * 0.5 * i)


def test_error_bars_follow_checkbox(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    assert n_marks(viewer, "Lines") == 1
    lines = [m for m in viewer.figure.marks if type(m).__name__ == "Lines"][0]
    scatter = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"][0]
    assert lines.x.shape == (len(scatter.x), 2)
    np.testing.assert_allclose(lines.y[:, 1] - lines.y[:, 0], 2 * 0.01)
    assert lines.colors == scatter.colors
    viewer.error_bars.value = False
    assert n_marks(viewer, "Lines") == 0
    viewer.error_bars.value = True
    assert n_marks(viewer, "Lines") == 1


def test_missing_error_column_means_no_error_bars(source_list):
    viewer = LightCurveViewer(make_table(drop=["mag_error"]), source_list)
    assert n_marks(viewer, "Scatter") == 1
    assert n_marks(viewer, "Lines") == 0
    assert "mag_error" in viewer.quantity_note.value
    viewer.quantity.value = "Relative flux"
    assert n_marks(viewer, "Lines") == 1


def test_note_lists_missing_quantities(source_list):
    viewer = LightCurveViewer(make_table(drop=["mag_cal"]), source_list)
    assert "Calibrated magnitude" not in viewer.quantity.options
    assert (
        "Calibrated magnitude not available: no mag_cal column in the file"
        in viewer.quantity_note.value
    )


def test_nan_points_dropped(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1,)
    scatter = viewer.figure.marks[0]
    # star 1 has one NaN mag_inst out of N_POINTS
    assert len(scatter.x) == N_POINTS - 1
    assert np.all(np.isfinite(scatter.y))
    viewer.quantity.value = "Relative flux"
    assert len(viewer.figure.marks[0].x) == N_POINTS - 1


def test_nan_error_keeps_point_but_not_bar():
    t = QTable(
        {
            "star_id": [1] * 6,
            "passband": ["V"] * 6,
            "bjd": 2459910.0 + np.arange(6) * 0.01,
            "mag_inst": [15.0, 15.1, np.nan, np.nan, 15.2, 15.3],
            "mag_error": [0.01, np.nan, 0.01, 0.01, np.nan, 0.01],
        }
    )
    viewer = LightCurveViewer(t)
    scatter = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"][0]
    assert len(scatter.x) == 4
    assert n_marks(viewer, "Lines") == 1
    lines = [m for m in viewer.figure.marks if type(m).__name__ == "Lines"][0]
    assert lines.x.shape == (2, 2)
    viewer.error_bars.value = False
    assert n_marks(viewer, "Lines") == 0
    scatter = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"][0]
    assert len(scatter.x) == 4


def test_source_list_without_marker_name_column(table):
    assert star_options(table, Table({"star_id": [1, 2]}))[0] == ("  1", 1)


def test_masked_time_and_column_give_nan():
    mask = [False, True, False]
    t = QTable(
        {
            "bjd": Time(
                np.ma.array([2459910.0, 2459910.1, 2459910.2], mask=mask),
                format="jd",
                scale="tdb",
            ),
            "relative_flux": MaskedColumn([1.0, 2.0, 3.0], mask=mask),
        }
    )
    x, _ = x_axis_values(t, "BJD")
    np.testing.assert_allclose(x, [2910.0, np.nan, 2910.2])
    values, errors = quantity_values(t, "Relative flux")
    # no star_id, so the whole table is one star with median 2
    np.testing.assert_allclose(values, [0.5, np.nan, 1.5])
    assert errors is None


def test_empty_selection_gives_no_marks(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.stars.value = ()
    assert viewer.figure.marks == []


def test_y_axis_reversed_for_magnitudes(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    assert viewer.y_scale.reverse is True
    viewer.quantity.value = "Relative flux"
    assert viewer.y_scale.reverse is False
    viewer.quantity.value = "Differential magnitude"
    assert viewer.y_scale.reverse is True
    assert viewer.figure.axes[1].label == "Differential magnitude"


def test_x_axis_dropdown_changes_marks_and_label(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.x_axis.value = "Airmass"
    assert viewer.figure.axes[0].label == "Airmass"
    assert viewer.figure.marks[0].x.max() < 2
    viewer.x_axis.value = "Hours since first image"
    # R starts half a day after V in the whole table
    assert viewer.figure.marks[0].x.min() == pytest.approx(12.0)


def test_title(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.title.value = "My star"
    assert viewer.figure.title == "My star"


def test_figure_is_kept(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    figure = viewer.figure
    viewer.quantity.value = "Relative flux"
    viewer.passband.value = "V"
    assert viewer.figure is figure
    assert viewer.children[0] is viewer.plot
    assert viewer.plot.children[0] is figure


def test_loads_from_files(tmp_path, table, source_list):
    photometry_path = tmp_path / "photometry.ecsv"
    source_path = tmp_path / "source_locations.ecsv"
    table.write(photometry_path)
    source_list.write(source_path)

    # PhotometryData needs a full set of stellarphot columns, so read the
    # file as a plain table here.
    from unittest import mock

    with mock.patch("stellarphot.PhotometryData.read", QTable.read):
        viewer = LightCurveViewer(photometry_path, source_path)
    assert viewer.stars.value == (3,)
    assert viewer.stars.options[0][0] == "  2 APASS comparison"


def test_redraw_closes_replaced_marks(table, source_list):
    from ipywidgets import Widget

    def ids(marks):
        return {m.model_id for m in marks}

    viewer = LightCurveViewer(table, source_list)
    viewer.error_bars.value = True
    first = list(viewer.figure.marks)
    first_ids = ids(first)
    registered = set(Widget._active_widgets)
    # The offset slider fires continuously while dragging, so a redraw must
    # not leave the marks it replaces registered.
    for i in range(20):
        viewer.offset.value = 0.1 * (i + 1)
    assert all(m.comm is None for m in first)
    assert not first_ids & set(Widget._active_widgets)
    # Only the current marks are new since the baseline.
    assert set(Widget._active_widgets) - registered == ids(viewer.figure.marks)
    # Clearing the plot closes the last marks too.
    last = list(viewer.figure.marks)
    viewer.stars.value = ()
    assert viewer.figure.marks == []
    assert all(m.comm is None for m in last)


def test_y_range_follows_selection(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.error_bars.value = False

    def extent(star):
        rows = (table["passband"] == "V") & (table["star_id"] == star)
        y = np.asarray(table["mag_inst"][rows], dtype=float)
        return np.nanmin(y), np.nanmax(y)

    for star in (2, 3):
        viewer.stars.value = (star,)
        low, high = extent(star)
        pad = (high - low) * 0.05
        assert viewer.y_scale.min == pytest.approx(low - pad)
        assert viewer.y_scale.max == pytest.approx(high + pad)
    # error bars widen the range
    viewer.error_bars.value = True
    low, high = extent(3)
    assert viewer.y_scale.min < low - 0.01
    assert viewer.y_scale.max > high + 0.01
    # nothing plotted: back to automatic
    viewer.stars.value = ()
    assert viewer.y_scale.min is None and viewer.y_scale.max is None


def test_x_range_follows_axis_choice(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (2,)
    rows = (table["passband"] == "V") & (table["star_id"] == 2)
    bjd = np.asarray(table["bjd"][rows], dtype=float)
    first = np.nanmin(np.asarray(table["bjd"], dtype=float))
    expected = {
        "BJD": bjd - BJD_OFFSET,
        "Hours since first image": (bjd - first) * 24,
        "Airmass": np.asarray(table["airmass"][rows], dtype=float),
    }
    # Visit the choices twice so each change starts from a different range.
    for choice in list(expected) + list(expected):
        viewer.x_axis.value = choice
        low, high = np.nanmin(expected[choice]), np.nanmax(expected[choice])
        pad = (high - low) * 0.05
        assert viewer.x_scale.min == pytest.approx(low - pad)
        assert viewer.x_scale.max == pytest.approx(high + pad)


def test_note_is_faded(source_list):
    viewer = LightCurveViewer(make_table(drop=["mag_cal"]), source_list)
    assert "opacity: 0.6" in viewer.quantity_note.value
    assert viewer.quantity_note.layout.max_width == "420px"


def scatters(viewer):
    return [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"]


def make_two_night_table(with_night_column=True):
    rows = []
    # Each night starts at 21:36 UTC, so from Greenwich to the Americas the
    # noon before it is on the UTC date of the start, as the night column says.
    for night, start in ((60000, 2460001.4), (60003, 2460004.4)):
        for star in (1, 2):
            for k in range(N_POINTS):
                bjd = start + k * 0.01
                rows.append(
                    (star, "V", bjd, 1.0 + k * 0.01, 15.0 + 0.1 * k, 0.01, night)
                )
    names = ["star_id", "passband", "bjd", "airmass", "mag_inst", "mag_error", "night"]
    t = QTable(rows=rows, names=names)
    if not with_night_column:
        t.remove_column("night")
    return t


def test_night_keys_from_night_column():
    t = make_two_night_table()
    keys = night_keys(t)
    np.testing.assert_array_equal(keys, t["night"])
    assert night_options(keys) == [("2023-02-25", 60000), ("2023-02-28", 60003)]
    assert night_label(60000) == "2023-02-25"


def test_night_keys_from_gaps_in_bjd():
    t = make_two_night_table(with_night_column=False)
    keys = night_keys(t)
    # MJD of the (Greenwich) noon before the first image of each night
    expected = np.where(np.asarray(t["bjd"]) < 2460002, 60000, 60003)
    np.testing.assert_array_equal(keys, expected)
    assert [k for _, k in night_options(keys)] == [60000, 60003]
    # one night, however it straddles a day boundary, is one night
    one = QTable({"bjd": 2460000.9 + np.arange(5) * 0.1})
    assert len(night_options(night_keys(one))) == 1
    # a row with no time has no night
    t["bjd"][0] = np.nan
    assert night_keys(t)[0] == -1
    assert -1 not in [k for _, k in night_options(night_keys(t))]


def test_night_keys_match_stellarphot_night_column():
    # stellarphot labels a night by the local noon before it; the fallback
    # must agree, so files with and without the column read the same.
    from astropy.time import Time

    t = make_two_night_table(with_night_column=False)
    t["bjd"] = Time(t["bjd"], format="jd", scale="tdb")
    # from the Feder Observatory (UTC-6 whole hours) 21:36 UTC is 15:36 of
    # the same date, so the same nights as at Greenwich
    np.testing.assert_array_equal(night_keys(t, longitude=-96.45), night_keys(t))
    # a session at 14:24 UTC is 08:24 at Feder: the end of the night before
    t["bjd"] = 2460001.1 + np.arange(len(t)) * 0.001
    assert set(night_keys(t)) == {60000}
    assert set(night_keys(t, longitude=-96.45)) == {59999}
    # a session at 11:00 UTC is 13:00 two hours east: the next night
    t["bjd"] = 2460001.958 + np.arange(len(t)) * 0.001
    assert set(night_keys(t)) == {60000}
    assert set(night_keys(t, longitude=-96.45)) == {60000}
    assert set(night_keys(t, longitude=30)) == {60001}


def test_night_keys_from_gaps_are_unique():
    # two sessions on the same UTC date: one just after midnight, one in the
    # evening. Each must be its own night.
    t = QTable(
        {
            "bjd": np.concatenate(
                [2460000.55 + np.arange(5) * 0.01, 2460001.3 + np.arange(5) * 0.01]
            )
        }
    )
    keys = night_keys(t)
    assert len(night_options(keys)) == 2
    assert keys[0] != keys[-1]
    # a single image at local noon, then a session the same evening
    t = QTable({"bjd": [2460000.5, 2460001.2, 2460001.21, 2460004.2]})
    keys = night_keys(t)
    assert len(set(keys)) == 3
    assert list(keys) == sorted(keys)
    # row order does not matter
    keys = night_keys(QTable({"bjd": [2460004.2, 2460001.21, 2460000.5, 2460001.2]}))
    assert keys[1] == keys[3]
    assert keys[0] > keys[1] > keys[2]


def test_night_keys_use_longitude_from_table():
    t = make_two_night_table(with_night_column=False)
    # 14:24 UTC: the night before at Feder, the night after at Greenwich
    t["bjd"] = 2460001.1 + np.arange(len(t)) * 0.001
    assert observatory_longitude(t) is None
    assert set(night_keys(t)) == {60000}

    # as stellarphot's PhotometryData carries it
    class Observatory:
        longitude = -96.45 * u.deg

    t.observatory = Observatory()
    assert observatory_longitude(t) == pytest.approx(-96.45)
    assert set(night_keys(t)) == {59999}
    # as a plain table read from a stellarphot file carries it
    del t.observatory
    t.meta["__attributes__"] = {"observatory": {"longitude": "263.55 deg"}}
    assert observatory_longitude(t) == pytest.approx(-96.45)
    assert set(night_keys(t)) == {59999}
    t.meta["__attributes__"] = {"observatory": {"longitude": "what"}}
    assert observatory_longitude(t) is None
    assert set(night_keys(t)) == {60000}


def test_night_column_with_nan():
    t = make_two_night_table()
    t["night"] = t["night"].astype(float)
    t["night"][0] = np.nan
    keys = night_keys(t)
    assert keys[0] == -1
    assert night_options(keys) == [("2023-02-25", 60000), ("2023-02-28", 60003)]
    t["night"] = MaskedColumn(t["night"], mask=[True] + [False] * (len(t) - 1))
    assert night_keys(t)[0] == -1


def test_night_keys_without_times():
    assert list(night_keys(QTable({"star_id": [1, 2]}))) == [-1, -1]


def test_night_dropdown_hidden_for_one_night(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    assert viewer.night not in viewer.controls.children
    assert viewer.night.value == ALL_NIGHTS


@pytest.mark.parametrize("with_night_column", [True, False])
def test_night_dropdown_picks_a_night(with_night_column):
    t = make_two_night_table(with_night_column)
    viewer = LightCurveViewer(t)
    viewer.error_bars.value = False
    assert viewer.night in viewer.controls.children
    assert viewer.night.options == (
        ("All nights", ALL_NIGHTS),
        ("2023-02-25", 60000),
        ("2023-02-28", 60003),
    )
    assert viewer.night.value == ALL_NIGHTS
    assert sum(len(s.x) for s in scatters(viewer)) == 2 * N_POINTS

    viewer.night.value = 60003
    assert len(scatters(viewer)) == 1
    scatter = viewer.figure.marks[0]
    assert len(scatter.x) == N_POINTS
    assert scatter.x.min() == pytest.approx(3004.4)
    # the x axis follows the night
    assert viewer.x_scale.min == pytest.approx(3004.4 - 0.05 * 0.05)
    assert viewer.x_scale.max == pytest.approx(3004.45 + 0.05 * 0.05)

    # hours count from the first image of the night that is shown
    viewer.x_axis.value = "Hours since first image"
    assert viewer.figure.marks[0].x.min() == pytest.approx(0)
    viewer.night.value = ALL_NIGHTS
    assert max(s.x.max() for s in scatters(viewer)) == pytest.approx(3.05 * 24)


def test_each_night_gets_its_own_marker():
    t = make_two_night_table()
    viewer = LightCurveViewer(t)
    viewer.error_bars.value = False
    viewer.stars.value = (1, 2)
    marks = scatters(viewer)
    assert [m.labels[0] for m in marks] == [
        "  1, 2023-02-25",
        "  1, 2023-02-28",
        "  2, 2023-02-25",
        "  2, 2023-02-28",
    ]
    assert [m.marker for m in marks] == [MARKERS[0], MARKERS[1]] * 2
    # a star keeps its colour across nights
    assert marks[0].colors == marks[1].colors
    assert marks[0].colors != marks[2].colors
    assert all(m.display_legend for m in marks)
    assert all(len(m.x) == N_POINTS for m in marks)
    # one error-bar mark per star, not per night
    viewer.error_bars.value = True
    assert n_marks(viewer, "Lines") == 2
    assert n_marks(viewer, "Scatter") == 4
    # a single night: plain labels and the first marker
    viewer.night.value = 60003
    marks = scatters(viewer)
    assert [m.labels[0] for m in marks] == ["  1", "  2"]
    assert all(m.marker == MARKERS[0] for m in marks)
    # a star seen on one night only has one mark
    viewer.night.value = ALL_NIGHTS
    t = make_two_night_table()
    t = t[~((t["star_id"] == 2) & (t["night"] == 60003))]
    viewer = LightCurveViewer(t)
    viewer.stars.value = (1, 2)
    assert [m.labels[0] for m in scatters(viewer)] == [
        "  1, 2023-02-25",
        "  1, 2023-02-28",
        "  2, 2023-02-25",
    ]


def test_one_night_file_uses_plain_markers(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1, 2)
    marks = scatters(viewer)
    assert [m.labels[0] for m in marks] == ["  1 VSX", "  2 APASS comparison"]
    assert all(m.marker == "circle" for m in marks)


def test_night_options_follow_passband():
    t = make_two_night_table()
    # second night only in R
    t["passband"][t["night"] == 60003] = "R"
    viewer = LightCurveViewer(t)
    assert viewer.passband.value == "R"
    assert [k for _, k in viewer.night.options] == [ALL_NIGHTS, 60003]
    viewer.night.value = 60003
    viewer.passband.value = "V"
    assert [k for _, k in viewer.night.options] == [ALL_NIGHTS, 60000]
    assert viewer.night.value == ALL_NIGHTS
    assert len(viewer.figure.marks[0].x) == N_POINTS


def test_relative_flux_scaled_over_all_nights():
    t = make_two_night_table()
    t["relative_flux"] = np.where(t["night"] == 60000, 1.0, 3.0)
    viewer = LightCurveViewer(t)
    viewer.quantity.value = "Relative flux"
    viewer.night.value = 60003
    # the median over both nights is 2, so this night sits at 1.5, not 1
    np.testing.assert_allclose(viewer.figure.marks[0].y, 1.5)


def test_reset_view_refits_current_points(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    x_min, x_max = viewer.x_scale.min, viewer.x_scale.max
    y_min, y_max = viewer.y_scale.min, viewer.y_scale.max
    # zoom in, as the pan/zoom interaction would
    viewer.x_scale.min, viewer.x_scale.max = x_min + 0.02, x_max - 0.02
    viewer.y_scale.min, viewer.y_scale.max = y_min + 0.1, y_max - 0.1
    viewer.reset_view.click()
    assert (viewer.x_scale.min, viewer.x_scale.max) == (x_min, x_max)
    assert (viewer.y_scale.min, viewer.y_scale.max) == (y_min, y_max)
    # zoom, then plot something else: the reset fits the new points
    viewer.x_scale.min, viewer.x_scale.max = x_min + 0.02, x_max - 0.02
    viewer.quantity.value = "Relative flux"
    viewer.y_scale.min, viewer.y_scale.max = 0.99, 1.01
    viewer.reset_view.click()
    y = viewer.figure.marks[0].y
    assert viewer.y_scale.min < y.min()
    assert viewer.y_scale.max > y.max()


def test_png_file_name():
    assert png_file_name("") == "light-curve.png"
    assert png_file_name("   ") == "light-curve.png"
    assert png_file_name("TIC 1234") == "TIC 1234.png"
    assert png_file_name(" V: 2023/02/25  night 1? ") == "V- 2023-02-25 night 1.png"
    assert png_file_name("...") == "light-curve.png"


def test_save_png_uses_title(table, source_list):
    from unittest import mock

    viewer = LightCurveViewer(table, source_list)
    with mock.patch.object(type(viewer.figure), "save_png") as save:
        viewer.save_png.click()
        save.assert_called_once_with("light-curve.png")
        save.reset_mock()
        viewer.title.value = "My star"
        viewer.save_png.click()
        save.assert_called_once_with("My star.png")


def test_pan_zoom_button_sets_interaction(table, source_list):
    """
    The cursor readout is always the figure's interaction; the button only
    hands the mouse on from it to pan/zoom, and takes it back.
    """
    viewer = LightCurveViewer(table, source_list)
    assert viewer.figure.display_toolbar is False
    mouse = viewer.figure.interaction
    assert type(mouse).__name__ == "MouseInteraction"
    assert mouse.next is None
    viewer.pan_zoom.value = True
    assert viewer.figure.interaction is mouse
    interaction = mouse.next
    assert type(interaction).__name__ == "PanZoom"
    assert interaction.scales == {"x": [viewer.x_scale], "y": [viewer.y_scale]}
    viewer.pan_zoom.value = False
    assert viewer.figure.interaction is mouse
    assert mouse.next is None
    assert list(viewer.view_buttons.children) == [
        viewer.pan_zoom,
        viewer.reset_view,
        viewer.save_png,
    ]


def move_mouse(viewer, x, y):
    """Send the viewer the message the browser sends when the mouse moves to (x, y)."""
    content = {"event": "mousemove", "pixel": {"x": 10, "y": 20}, "domain": {"x": x, "y": y}}
    viewer.figure.interaction._handle_custom_msg(content, [])


def readout_text(viewer):
    """The text of the cursor readout, without the HTML around it."""
    return re.sub("<[^>]*>", "", viewer.cursor_readout.value)


def test_cursor_readout_mouse_interaction(table, source_list):
    """
    The readout listens for mouse moves and leaves only, in the coordinates
    of the plot's own scales, and sits between the plot and its buttons.
    """
    viewer = LightCurveViewer(table, source_list)
    mouse = viewer.figure.interaction
    assert mouse.x_scale is viewer.x_scale
    assert mouse.y_scale is viewer.y_scale
    assert mouse.events == ["mousemove", "mouseleave", "click"]
    assert mouse.move_throttle == 70
    assert viewer.plot.children[0] is viewer.figure
    assert list(viewer.readouts.children) == [
        viewer.cursor_readout,
        viewer.point_readout,
        viewer.exclude_buttons,
        viewer.save_row,
        viewer.view_buttons,
        viewer.fit_row,
        viewer.fit_readout,
    ]
    assert list(viewer.plot.children[1].children) == [viewer.readouts, viewer.cutout]
    assert viewer.cursor_readout.value == ""


def test_cursor_readout_bjd(table, source_list):
    """
    With BJD on the x axis, the readout gives BJD less the offset to five
    places, labelled as the axis is, and y to four. The UTC is left to the
    axis along the top.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.quantity.value = "Relative flux"
    assert viewer.x_axis.value == "BJD"
    move_mouse(viewer, 2910.123456, 1.023456)
    assert readout_text(viewer) == "BJD \u2212 2457000 = 2910.12346; Relative flux = 1.0235"


def test_cursor_readout_hours_and_airmass(table, source_list):
    """
    For hours since the first image and for airmass, the readout gives x
    to four places with the label of the axis, and y.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.quantity.value = "Relative flux"
    viewer.x_axis.value = "Hours since first image"
    move_mouse(viewer, 1.234567, 0.98)
    assert readout_text(viewer) == (
        "Hours since first image = 1.2346; Relative flux = 0.9800"
    )
    viewer.x_axis.value = "Airmass"
    move_mouse(viewer, 1.25, 0.98)
    assert readout_text(viewer) == "Airmass = 1.2500; Relative flux = 0.9800"


def test_cursor_readout_magnitude_on_reversed_axis(table, source_list):
    """
    On a magnitude plot, whose y axis is reversed, the readout gives the
    magnitude the browser reports, labelled with the quantity shown.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.quantity.value = "Instrumental magnitude"
    assert viewer.y_scale.reverse
    viewer.x_axis.value = "Airmass"
    move_mouse(viewer, 1.2, 15.12345)
    assert readout_text(viewer) == "Airmass = 1.2000; Instrumental magnitude = 15.1235"


def test_cursor_readout_hidden_when_mouse_leaves(table, source_list):
    """
    The readout is hidden, keeping its text and so its height, when the
    mouse leaves the plot, and also if the browser sends no position (as
    before there is anything on the axes); it shows again on the next move.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.x_axis.value = "Airmass"
    readout = viewer.cursor_readout
    move_mouse(viewer, 1.2, 15.0)
    assert readout.layout.visibility == "visible"
    text = readout.value
    content = {"event": "mouseleave", "pixel": {"x": 0, "y": 0}, "domain": {"x": 1.2, "y": 15}}
    viewer.figure.interaction._handle_custom_msg(content, [])
    assert readout.layout.visibility == "hidden"
    assert readout.value == text
    move_mouse(viewer, 1.3, 15.0)
    assert readout.layout.visibility == "visible"
    move_mouse(viewer, None, None)
    assert readout.layout.visibility == "hidden"


def click(viewer, x, y, width=500, height=300):
    """
    Send the viewer the message the browser sends for a click at (x, y).

    The pixels are worked out as the browser would for a plot area of
    ``width`` by ``height`` pixels showing the current ranges of the axes.
    """
    xs, ys = viewer.x_scale, viewer.y_scale
    pixel_x = (x - xs.min) / (xs.max - xs.min) * width
    from_top = y - ys.min if ys.reverse else ys.max - y
    pixel_y = from_top / (ys.max - ys.min) * height
    content = {"event": "click", "pixel": {"x": pixel_x, "y": pixel_y}, "domain": {"x": x, "y": y}}
    viewer.figure.interaction._handle_custom_msg(content, [])


def point_text(viewer):
    """The text under the plot about the point clicked, without the HTML around it."""
    return re.sub("<[^>]*>", "", viewer.point_readout.value)


def test_click_on_point_shows_value_error_and_bjd(table, source_list):
    """
    A click a few pixels from a point gives the point's own value, its
    error, and its BJD less the offset (2459910.52, in the R band). The
    point is marked as selected.
    """
    viewer = LightCurveViewer(table, source_list)
    assert viewer.quantity.value == "Instrumental magnitude"
    assert viewer.point_readout.value == ""
    mark = viewer.figure.marks[0]
    x, y = mark.x[2], mark.y[2]
    assert x == pytest.approx(2459910.52 - BJD_OFFSET)
    # 3 pixels right of the point, on a 500 pixel wide plot
    click(viewer, x + 3 / 500 * (viewer.x_scale.max - viewer.x_scale.min), y)
    assert point_text(viewer) == (
        f"Instrumental magnitude = {y:.4f} \u00b1 0.0100 at BJD \u2212 2457000 = 2910.52000"
    )
    assert viewer.point_readout.layout.visibility == "visible"
    assert mark.selected == [2]


def test_click_away_from_points_does_nothing(table, source_list):
    """
    A click more than the tolerance from every point changes nothing: the
    last point clicked is still shown.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.x_axis.value = "Airmass"
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[1], mark.y[1])
    text = viewer.point_readout.value
    assert text
    # 20 pixels below the point, on a 300 pixel high plot
    span = viewer.y_scale.max - viewer.y_scale.min
    click(viewer, mark.x[4], mark.y[4] + 20 / 300 * span)
    assert viewer.point_readout.value == text
    assert mark.selected == [1]


def test_click_nearest_point_in_pixels(table, source_list):
    """
    Of two points, the one nearer on the screen is picked, even when the
    other is nearer in the units of the axes.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.x_axis.value = "Airmass"
    viewer.quantity.value = "Relative flux"
    mark = viewer.figure.marks[0]
    viewer.x_scale.min, viewer.x_scale.max = 1.0, 2.0
    viewer.y_scale.min, viewer.y_scale.max = 0.0, 0.01
    mark.x, mark.y = np.array([1.5, 1.505]), np.array([0.005, 0.0052])
    viewer._series = [(mark, "", mark.y, None, None, None, None, None, None)]
    # On 500 x 300 pixels: point 0 is 1 pixel right and 6 pixels down;
    # point 1 is 1.5 pixels left and 0 pixels down. Point 0 is nearer
    # in axis units, point 1 on the screen.
    click(viewer, 1.502, 0.0052)
    assert mark.selected == [1]
    assert point_text(viewer) == "Relative flux = 0.0052 at Airmass = 1.5050"


def test_click_names_the_series_and_leaves_out_the_offset(table, source_list):
    """
    With more than one star, and binned points over single images, the
    text says which the point belongs to; its value is the one measured,
    not where the offset has moved it on the plot.
    """
    viewer = LightCurveViewer(table, source_list)
    viewer.x_axis.value = "Airmass"
    viewer.stars.value = (2, 3)
    viewer.offset.value = 0.5
    scatters = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"]
    second = scatters[1]
    measured = second.y[0] + 0.5  # moved up the screen: magnitudes go down
    click(viewer, second.x[0], second.y[0])
    assert point_text(viewer).startswith(f"  3 TESS Targets: Instrumental magnitude = {measured:.4f} ")
    viewer.bin_minutes.value = 30
    faded = viewer.figure.marks[0]
    click(viewer, faded.x[0], faded.y[0])
    assert point_text(viewer).startswith("  2 APASS comparison, single image: ")


def test_click_gives_the_file_of_a_single_image_but_not_of_a_bin(table, source_list):
    """
    When the table has a file column, a click on a point that is one image
    ends with the name of that image's file (here the fourth image of star 2
    in R, counting past the six of star 2 in V), written so that an & in the
    name shows as an &. A click on a binned point names no file, since the
    bin is an average of several images; the single images behind the bins
    still do. The fixture table has no file column, and other tests show
    that no file is named then.
    """
    table["file"] = [f"m&m-{row:03d}.fit" for row in range(len(table))]
    in_r = np.flatnonzero((table["star_id"] == 2) & (table["passband"] == "R"))
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "R"
    viewer.stars.value = (2,)
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[3], mark.y[3])
    assert point_text(viewer).endswith(f"; file m&amp;m-{in_r[3]:03d}.fit")
    assert f"; file m&amp;m-{in_r[3]:03d}.fit" in viewer.point_readout.value

    viewer.bin_minutes.value = 30
    faded, binned = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"]
    click(viewer, binned.x[0], binned.y[0])
    assert "file" not in point_text(viewer)
    click(viewer, faded.x[5], faded.y[5])
    assert point_text(viewer).endswith(f"; file m&amp;m-{in_r[5]:03d}.fit")


def test_click_point_without_error_and_cleared_on_redraw(source_list):
    """
    A quantity with no error column gives the value alone; plotting
    something else hides the text, since that point may be gone.
    """
    viewer = LightCurveViewer(make_table(drop=["mag_error"]), source_list)
    viewer.x_axis.value = "Airmass"
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[0], mark.y[0])
    assert point_text(viewer) == (
        f"Instrumental magnitude = {mark.y[0]:.4f} at Airmass = {mark.x[0]:.4f}"
    )
    viewer.x_axis.value = "BJD"
    assert viewer.point_readout.layout.visibility == "hidden"
    assert viewer._series and viewer._series[0][0] is viewer.figure.marks[0]


def test_plot_narrows_and_controls_wrap_in_a_narrow_window(table, source_list):
    # A plot of fixed width was cut off on the right in a narrow window.
    viewer = LightCurveViewer(table, source_list)
    assert viewer.layout.flex_flow == "row wrap"
    assert viewer.figure.layout.width == "100%"
    # Starts at full width, may shrink, never grows.
    assert viewer.plot.layout.flex == "0 1 650px"
    assert viewer.plot.layout.min_width == "250px"


def test_bin_points_averages_within_bins():
    # Images every 4 minutes; 10-minute bins hold 3, 2 and 1 of them.
    minutes = np.array([0, 4, 8, 12, 16, 20.0])
    bjd = 2460000.0 + minutes / (24 * 60)
    x = minutes.copy()
    y = np.array([1.0, 2, 3, 4, 5, 6])
    err = np.full(6, 0.3)
    keys = np.zeros(6, dtype=int)
    bx, by, berr, bkeys = bin_points(bjd, x, y, err, keys, 10)
    np.testing.assert_allclose(bx, [4, 14, 20])
    np.testing.assert_allclose(by, [2, 4.5, 6])
    np.testing.assert_allclose(berr, [0.3 / np.sqrt(3), 0.3 / np.sqrt(2), 0.3])
    np.testing.assert_array_equal(bkeys, [0, 0, 0])


def test_bin_points_zero_is_no_binning():
    bjd = np.array([1.0, 2.0])
    x, y, keys = bjd.copy(), np.array([3.0, 4.0]), np.zeros(2, dtype=int)
    out = bin_points(bjd, x, y, None, keys, 0)
    assert out[0] is x and out[1] is y and out[2] is None


def test_bin_points_never_mixes_nights_and_nan_error():
    bjd = np.array([10.0, 10.001, 11.0, 11.001])
    y = np.array([1.0, 3.0, 5.0, 7.0])
    err = np.array([0.1, np.nan, 0.1, 0.1])
    keys = np.array([7, 7, 8, 8])
    # A bin a day and a half wide would span both nights if keys were ignored.
    bx, by, berr, bkeys = bin_points(bjd, bjd, y, err, keys, 36 * 60)
    np.testing.assert_allclose(by, [2, 6])
    np.testing.assert_array_equal(bkeys, [7, 8])
    assert np.isnan(berr[0]) and np.isfinite(berr[1])


def binned(viewer):
    return [s for s in scatters(viewer) if s.display_legend]


def faded(viewer):
    return [s for s in scatters(viewer) if not s.display_legend]


def test_viewer_bins_points(table, source_list):
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (2,)
    assert len(scatters(viewer)[0].x) == N_POINTS
    # Images are 14.4 minutes apart, so 30-minute bins hold 3, 2 and 1.
    viewer.bin_minutes.value = 30
    (scatter,) = binned(viewer)
    assert len(scatter.x) == 3
    # Every image is still shown, faded, behind the bins.
    (raw,) = faded(viewer)
    assert len(raw.x) == N_POINTS
    assert raw.opacities[0] < 1
    assert viewer.figure.marks[0] is raw
    # Error bars on the images as well as on the bins, faded too.
    lines = [m for m in viewer.figure.marks if type(m).__name__ == "Lines"]
    assert sorted(m.x.shape[0] for m in lines) == [3, N_POINTS]
    faded_bars = [m for m in lines if m.x.shape[0] == N_POINTS][0]
    assert faded_bars.opacities[0] == raw.opacities[0]
    viewer.error_bars.value = False
    assert not any(type(m).__name__ == "Lines" for m in viewer.figure.marks)
    viewer.error_bars.value = True
    viewer.x_axis.value = "Airmass"
    assert len(binned(viewer)[0].x) == 3
    viewer.bin_minutes.value = 0
    assert faded(viewer) == []
    assert len(scatters(viewer)[0].x) == N_POINTS


def test_viewer_binning_keeps_night_markers():
    viewer = LightCurveViewer(make_two_night_table())
    viewer.stars.value = (1,)
    viewer.bin_minutes.value = 30
    assert [len(s.x) for s in binned(viewer)] == [3, 3]
    assert [len(s.x) for s in faded(viewer)] == [2 * N_POINTS]


def test_bin_control_hidden_without_times(source_list):
    viewer = LightCurveViewer(make_table(drop=["bjd"]), source_list)
    assert viewer.bin_minutes not in viewer.controls.children


@pytest.mark.parametrize(
    "low, high, expected, decimals",
    [
        # One night of BJD - 2457000.
        (4375.588, 4375.818, [4375.60, 4375.65, 4375.70, 4375.75, 4375.80], 2),
        # Steps of 1, 2 and 5, and of ten times the largest of those.
        (0.5, 5.5, [1, 2, 3, 4, 5], 0),
        (4375.1, 4384.9, [4376, 4378, 4380, 4382, 4384], 0),
        (4370.0, 4399.0, [4370, 4375, 4380, 4385, 4390, 4395], 0),
        (99.0, 595.0, [100, 200, 300, 400, 500], 0),
        # Steps smaller than one need decimal places.
        (4375.6001, 4375.6049, [4375.601, 4375.602, 4375.603, 4375.604], 3),
        # A range that crosses zero.
        (-0.31, 0.31, [-0.2, 0.0, 0.2], 1),
        # Six tenths from end to end: seven ticks a tenth apart is one too many.
        (2910.0, 2910.6, [2910.0, 2910.2, 2910.4, 2910.6], 1),
    ],
)
def test_round_ticks_steps_and_decimals(low, high, expected, decimals):
    """The ticks are multiples of 1, 2 or 5 times a power of ten inside the
    range, with the number of decimal places that step needs."""
    ticks, got_decimals = round_ticks(low, high)
    np.testing.assert_allclose(ticks, expected, rtol=1e-14, atol=1e-14)
    assert got_decimals == decimals


@pytest.mark.parametrize("span", 10.0 ** np.arange(-5, 4, 0.2))
def test_round_ticks_never_more_than_the_limit(span):
    """Whatever the length of the range, there are at least two ticks and no
    more than the limit, all inside the range, and writing them with the
    decimal places given tells them apart and loses nothing."""
    low = 4375.6137
    high = low + span
    for max_ticks in (6, 9):
        ticks, decimals = round_ticks(low, high, max_ticks=max_ticks)
        assert 2 <= len(ticks) <= max_ticks
        assert np.all((ticks >= low) & (ticks <= high))
        written = [f"{t:.{decimals}f}" for t in ticks]
        assert len(set(written)) == len(ticks)
        np.testing.assert_allclose([float(w) for w in written], ticks, rtol=1e-13)


@pytest.mark.parametrize("low, high", [(np.nan, 1.0), (0.0, np.inf), (2.0, 1.0), (1.0, 1.0)])
def test_round_ticks_none_for_a_bad_range(low, high):
    """A range that is not finite, or is empty or backwards, gives no ticks
    rather than an error."""
    ticks, decimals = round_ticks(low, high)
    assert len(ticks) == 0
    assert decimals == 0


def test_utc_ticks_at_round_times_of_day():
    """Over part of a night the ticks are at round UTC times, labelled by
    the time of day, and each is at the BJD (in TDB) of that UTC time."""
    # 2459910.0 is 2022-11-26 12:00:00 TDB.
    bjd, labels, title = utc_ticks(2459910.0, 2459910.05)
    assert labels == ["12:00", "12:15", "12:30", "12:45", "13:00"]
    minutes_after_noon = np.array([0, 15, 30, 45, 60])
    expected = 2459910.0 + minutes_after_noon / (24 * 60) + TDB_MINUS_UTC
    np.testing.assert_allclose(bjd, expected, rtol=0, atol=TICK_TOLERANCE)
    assert title == "UTC (light-time corrected) on 2022-11-26"


def test_utc_ticks_agree_with_astropy():
    """Read back as times, the ticks are the UTC times their labels say."""
    bjd, labels, _ = utc_ticks(2460000.9, 2460001.2)
    utc = Time(bjd, format="jd", scale="tdb").utc
    # To the nearest second, then drop the seconds: "2023-02-25 10:00".
    utc.precision = 0
    assert [t[11:16] for t in utc.iso] == labels
    assert {t[17:] for t in utc.iso} == {"00"}
    assert labels == ["10:00", "12:00", "14:00", "16:00"]


def test_utc_ticks_days_apart_are_labelled_by_date():
    """Over several nights the ticks are at 0h UTC and labelled by the month
    and day, with the year in the label of the axis."""
    bjd, labels, title = utc_ticks(2460000.5, 2460004.4)
    assert labels == ["Feb 25", "Feb 26", "Feb 27", "Feb 28"]
    # JD 2460000.5 is 0h on 2023-02-25.
    expected = 2460000.5 + np.arange(4) + TDB_MINUS_UTC
    np.testing.assert_allclose(bjd, expected, rtol=0, atol=TICK_TOLERANCE)
    assert title == "UTC date (light-time corrected), 2023"


def test_utc_ticks_over_a_new_year_are_dates_in_full():
    """When the ticks are days apart and not all in one year, each is
    labelled with its whole date, year included."""
    # 2022-12-29 12h TDB to 2023-01-03 12h TDB.
    _, labels, title = utc_ticks(2459943.0, 2459948.0)
    assert labels == [
        "2022-12-30", "2022-12-31", "2023-01-01", "2023-01-02", "2023-01-03",
    ]
    assert title == "UTC date (light-time corrected)"


def test_utc_ticks_under_a_minute_apart_show_seconds():
    """Zoomed in far enough for ticks a few seconds apart, the labels have
    the seconds in them."""
    _, labels, title = utc_ticks(2460000.4, 2460000.4005)
    assert labels == ["21:35:00", "21:35:10", "21:35:20", "21:35:30"]
    assert title == "UTC (light-time corrected) on 2023-02-24"


def test_utc_ticks_across_midnight_show_the_new_date():
    """When the range runs past midnight UTC, the tick at midnight is
    labelled with the date that starts there and the label of the axis
    gives the date the range starts on."""
    # About 21:36 UTC on 2023-02-24 to 02:24 UTC on 2023-02-25.
    _, labels, title = utc_ticks(2460000.4, 2460000.6)
    assert labels == ["22:00", "23:00", "Feb 25", "01:00", "02:00"]
    assert title == "UTC (light-time corrected) from 2023-02-24"


def test_utc_ticks_half_days_apart_alternate_date_and_noon():
    """Ticks 12 hours apart over a few days read date, 12:00, date, 12:00,
    so each noon can be told from the others by the dates either side."""
    # 2023-02-25 03:00 TDB to 2023-02-27 15:00 TDB.
    _, labels, title = utc_ticks(2460000.625, 2460003.125)
    assert labels == ["12:00", "Feb 26", "12:00", "Feb 27", "12:00"]
    assert title == "UTC (light-time corrected) from 2023-02-25"


@pytest.mark.parametrize(
    "low, high",
    [
        (np.nan, 2460000.0),
        (2460000.0, np.inf),
        (2460000.2, 2460000.1),
        (2460000.1, 2460000.1),
        # A tenth of a second, with no whole second of UTC in it.
        (2460000.4 + 0.2 / 86400, 2460000.4 + 0.3 / 86400),
        # From the year 5050 BC, which astropy has no calendar for.
        (-123000.0, 2460000.0),
    ],
)
def test_utc_ticks_none_for_a_range_with_no_ticks(low, high):
    """A range that is not finite, is empty or backwards, is too short to
    hold a tick, or reaches a date too far off to name gives no ticks rather
    than an error."""
    bjd, labels, title = utc_ticks(low, high)
    assert len(bjd) == 0
    assert labels == []
    assert title == ""


@pytest.mark.parametrize("span_days", 10.0 ** np.arange(-4, 5, 0.25))
def test_utc_ticks_never_more_than_the_limit(span_days):
    """From seconds to decades, a range gets at least two ticks, no more
    than the limit, all inside the range, in order and evenly spaced."""
    low = 2460000.123
    high = low + span_days
    for max_ticks in (6, 8):
        bjd, labels, _ = utc_ticks(low, high, max_ticks=max_ticks)
        assert 2 <= len(bjd) <= max_ticks
        assert len(labels) == len(bjd)
        assert np.all((bjd >= low) & (bjd <= high))
        spacing = np.diff(bjd)
        assert np.all(spacing > 0)
        # Even in UTC; in BJD that is even to within a leap second (about
        # 1.2e-5 of a day), should one ever fall between two ticks.
        np.testing.assert_allclose(spacing, spacing[0], rtol=0, atol=2e-5)


@pytest.mark.parametrize(
    "low, high",
    [
        # Decades from now, where the leap seconds are not known.
        (2500000.0, 2500000.3),
        # Before the year 1000, where the year has fewer than four digits.
        (2.0e6, 2.1e6),
    ],
)
def test_utc_ticks_far_from_now_without_warnings(low, high):
    """A date far in the future or the past still gets ticks, with whole
    dates for labels where there are any, and no warning gets out."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, labels, _ = utc_ticks(low, high)
    assert len(labels) >= 2
    if low == 2.0e6:
        assert labels[0] == "0763-09-19"


def test_utc_ticks_on_a_day_with_a_leap_second():
    """On a day that ends in a leap second the ticks are still at the times
    their labels say, to the second."""
    low = Time("2016-12-31 23:59:20", scale="utc").tdb.jd
    high = Time("2017-01-01 00:00:10", scale="utc").tdb.jd
    bjd, labels, _ = utc_ticks(low - 1e-7, high + 1e-7)
    assert labels == ["23:59:20", "23:59:30", "23:59:40", "23:59:50", "Jan 1", "00:00:10"]
    utc = Time(bjd, format="jd", scale="tdb").utc
    utc.precision = 0
    assert [t[11:] for t in utc.iso] == [
        "23:59:20", "23:59:30", "23:59:40", "23:59:50", "00:00:00", "00:00:10",
    ]


@pytest.mark.parametrize(
    "value, key",
    [
        # Each key is what String(value) gives in JavaScript (checked in node).
        (2910.0, "2910"),
        (2910.25, "2910.25"),
        (-3.0, "-3"),
        (-0.0, "0"),
        (0.1 + 0.2, "0.30000000000000004"),
        (4375.600800740741, "4375.600800740741"),
        # Python writes these with an exponent; JavaScript does not.
        (0.00001, "0.00001"),
        (-0.00025, "-0.00025"),
        (1e20, "100000000000000000000"),
    ],
)
def test_tick_label_key_is_what_javascript_writes(value, key):
    """The key of a tick label is the number as JavaScript writes it, for
    any number a tick can be: no ".0" on a whole number, no exponent, and
    otherwise the shortest text that reads back the same."""
    assert _tick_label_key(value) == key


def test_bjd_axis_has_round_ticks_written_in_full(table, source_list):
    """With BJD on the x axis the ticks are at round numbers and are written
    as plain decimals, not with an exponent, with four decimal places or as
    many more as it takes to tell them apart. The other x axes are left to
    bqplot, as before, and have no UTC axis or room for one above them."""
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (2,)
    bottom = viewer.figure.axes[0]
    # The points run from 2910.00 to 2910.05, and the axis a little past.
    np.testing.assert_allclose(bottom.tick_values, [2910.00, 2910.02, 2910.04], rtol=1e-14)
    assert bottom.tick_format == ".4f"

    # Zoomed out, as by the mouse, the ticks and their format follow.
    viewer.x_scale.min = 2900.5
    viewer.x_scale.max = 2925.5
    np.testing.assert_allclose(bottom.tick_values, [2910, 2920], rtol=1e-14)
    assert bottom.tick_format == ".4f"

    # Zoomed in to ticks 0.00005 of a day apart, there are five places.
    viewer.x_scale.min = 2910.00001
    viewer.x_scale.max = 2910.00011
    np.testing.assert_allclose(bottom.tick_values, [2910.00005, 2910.00010], rtol=1e-14)
    assert bottom.tick_format == ".5f"

    assert viewer.utc_axis.visible is True
    assert viewer.figure.fig_margin == dict(PLOT_MARGIN, top=PLOT_MARGIN_TOP_WITH_UTC)
    for choice in ("Hours since first image", "Airmass"):
        viewer.x_axis.value = choice
        assert bottom.tick_values is None
        assert bottom.tick_format is None
        assert bottom.num_ticks == 6
        assert viewer.utc_axis.visible is False
        assert viewer.figure.fig_margin == PLOT_MARGIN
    viewer.x_axis.value = "BJD"
    assert bottom.tick_format == ".4f"
    assert viewer.utc_axis.visible is True
    assert viewer.figure.fig_margin == dict(PLOT_MARGIN, top=PLOT_MARGIN_TOP_WITH_UTC)


def test_utc_axis_labels_the_bjd_axis(table, source_list):
    """With BJD on the x axis, the axis along the top has ticks at round UTC
    times within the plotted range, a label for every tick, and the date."""
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (2,)
    axis = viewer.utc_axis
    assert axis in viewer.figure.axes
    assert axis.side == "top"
    assert axis.scale is viewer.x_scale
    assert axis.visible is True
    # V runs from 12:00 to 13:12 TDB on 2022-11-26. With the padding the axis
    # runs from 11:55 to 13:14 UTC, so 13:15 is just off the end.
    ticks = np.asarray(axis.tick_values)
    expected = 2910.0 + np.array([0, 15, 30, 45, 60]) / (24 * 60) + TDB_MINUS_UTC
    np.testing.assert_allclose(ticks, expected, rtol=0, atol=TICK_TOLERANCE)
    assert [axis.tick_labels[_tick_label_key(t)] for t in ticks] == [
        "12:00", "12:15", "12:30", "12:45", "13:00",
    ]
    assert len(axis.tick_labels) == len(ticks)
    assert axis.label == "UTC (light-time corrected) on 2022-11-26"


def test_utc_axis_follows_pan_and_zoom(table, source_list):
    """When the range of the x axis is changed, as panning or zooming in the
    browser does, the UTC ticks are chosen again for the new range."""
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    # Zoom out to four days around the data: 2022-11-25 12h to 11-29 12h TDB.
    viewer.x_scale.min = 2909.0
    viewer.x_scale.max = 2913.0
    ticks = np.asarray(viewer.utc_axis.tick_values)
    assert [viewer.utc_axis.tick_labels[_tick_label_key(t)] for t in ticks] == [
        "Nov 26", "Nov 27", "Nov 28", "Nov 29",
    ]
    assert viewer.utc_axis.label == "UTC date (light-time corrected), 2022"
    assert np.all((ticks > 2909.0) & (ticks < 2913.0))
    # "Reset view" brings back the ticks for the points.
    viewer.fit_axes()
    assert viewer.utc_axis.label == "UTC (light-time corrected) on 2022-11-26"


def test_tick_values_are_sent_after_their_labels(table, source_list, monkeypatch):
    """The tick values of the BJD and UTC axes go to the browser after their
    labels and format, in the same message. bqplot draws ticks moved by new
    tick values with the labels it has when it gets them, so the other order
    leaves the old labels on the new ticks, or a bare number where a tick
    had no old label. The order must not depend on the order of a Python
    set, which changes from one kernel to the next."""
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    axes = (viewer.figure.axes[0], viewer.utc_axis)
    sent = {axis: [] for axis in axes}
    for axis in axes:
        monkeypatch.setattr(
            axis.comm,
            "send",
            lambda data, buffers=None, axis=axis: sent[axis].append(list(data["state"])),
        )

    # Whatever order the names come in, the tick values are last.
    names = ["tick_values", "tick_labels", "tick_format", "label"]
    for order in itertools.permutations(names):
        axes[1].send_state(order)
        assert sent[axes[1]][-1][-1] == "tick_values"
        assert sorted(sent[axes[1]][-1]) == sorted(names)

    # A zoom, as from the mouse, that changes the BJD format and every UTC tick.
    for axis in axes:
        sent[axis].clear()
    with viewer.x_scale.hold_trait_notifications():
        viewer.x_scale.min = 2910.00001
        viewer.x_scale.max = 2910.00011
    assert sent[axes[0]] == [["tick_format", "tick_values"]]
    assert sent[axes[1]][-1][-2:] == ["tick_labels", "tick_values"]


def test_utc_axis_hidden_with_nothing_plotted(table, source_list):
    """With no star selected there is no range to label, so the UTC axis is
    not drawn; it comes back with the points."""
    viewer = LightCurveViewer(table, source_list)
    viewer.stars.value = ()
    assert viewer.utc_axis.visible is False
    viewer.stars.value = (2,)
    assert viewer.utc_axis.visible is True


def test_no_utc_axis_without_bjd(source_list):
    """A table with no bjd column has no BJD axis to label, so the UTC axis
    is never drawn."""
    viewer = LightCurveViewer(make_table(drop=["bjd"]), source_list)
    assert viewer.utc_axis.visible is False


def test_viewer_opens_with_a_bjd_of_zero(table, source_list):
    """A file with a nonsense BJD of zero in it still opens and plots: the
    range then reaches dates there is no calendar for, so the UTC axis is
    left off, and it is back once the bad point is not plotted."""
    table["bjd"][2] = 0.0  # star 1, V
    viewer = LightCurveViewer(table, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1,)
    assert scatters(viewer)[0].x.min() == -2457000
    assert viewer.utc_axis.visible is False
    viewer.stars.value = (2,)
    assert viewer.utc_axis.visible is True



# Size of the test images, made different in x and y so that a mix-up of the
# two shows.
IMAGE_SHAPE = (300, 400)  # rows, columns


def write_star_image(path, x, y, shape=IMAGE_SHAPE):
    """
    Write a FITS image of flat sky with one bright pixel, the star, at
    (x, y), and a fainter one 10 pixels above it (larger y), so that
    which way up the cutout is drawn can be checked.

    The data are 16-bit integers with BZERO, as cameras write them, so that
    the scaling astropy does on reading is exercised as well.
    """
    data = np.full(shape, 1000, dtype=np.int32)
    data[y, x] = 30000
    if y + 10 < shape[0]:
        data[y + 10, x] = 15000
    hdu = fits.PrimaryHDU(data)
    hdu.scale("int16", bzero=32768)
    hdu.writeto(path)


@pytest.fixture
def photometry_folder(tmp_path):
    """
    A photometry file with two images beside it: in every row star 1 is at
    (120, 150), well inside the image, and star 2 at (3, 295), next to the
    left and top edges. The rows of image 2 name a file that is not there.
    Returns the path of the photometry file.
    """
    write_star_image(tmp_path / "image-0.fits", 120, 150)
    data = np.full(IMAGE_SHAPE, 1000.0, dtype=np.float32)
    data[295, 3] = 30000
    # Star 2 is in its own file, so each file has one bright pixel.
    fits.PrimaryHDU(data).writeto(tmp_path / "image-1.fits")
    rows = []
    for image in range(3):
        for star, (x, y) in ((1, (120.2, 149.8)), (2, (3.0, 295.0))):
            # Star 2 is looked for in image-1, so its file is that one.
            file_name = f"image-{image}.fits" if star == 1 or image == 2 else "image-1.fits"
            rows.append((star, "V", 2459910.0 + image * 0.01, 15.0 + 0.1 * image, 0.01, file_name, x, y, 5.0))
    table = QTable(
        rows=rows,
        names=["star_id", "passband", "bjd", "mag_inst", "mag_error", "file", "xcenter", "ycenter", "aperture"],
    )
    for name in ("xcenter", "ycenter", "aperture"):
        table[name].unit = u.pix
    path = tmp_path / "photometry.ecsv"
    table.write(path)
    return path


def file_viewer(path):
    """A viewer of the photometry file at ``path``, read as a plain table."""
    from unittest import mock

    with mock.patch("stellarphot.PhotometryData.read", QTable.read):
        return LightCurveViewer(path)


def png_pixels(png):
    """The RGB pixels of PNG bytes, as an array of rows, top row first."""
    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def test_read_cutout_centres_the_star(tmp_path):
    """
    The star at (120, 150) of the image is the middle pixel of the cutout,
    and the fainter pixel 10 above it is 10 rows further into the cutout:
    the known values come back, with BZERO applied.
    """
    path = tmp_path / "star.fits"
    write_star_image(path, 120, 150)
    cutout, x, y = read_cutout(path, 120.2, 149.8)
    half = CUTOUT_SIZE // 2
    assert cutout.shape == (CUTOUT_SIZE, CUTOUT_SIZE)
    assert cutout[half, half] == 30000
    assert cutout[half + 10, half] == 15000
    assert np.median(cutout) == 1000
    assert (x, y) == pytest.approx((half + 0.2, half - 0.2))


def test_read_cutout_reads_only_the_cutout(tmp_path, monkeypatch):
    """
    Only the square around the star is asked of the file, through
    ``hdu.section``, and the full image data are never loaded.
    """
    from astropy.io.fits.hdu.image import Section

    asked = []
    original = Section.__getitem__

    def recording_getitem(self, key):
        """Note which part of the image was asked for, then read it."""
        asked.append(key)
        return original(self, key)

    monkeypatch.setattr(Section, "__getitem__", recording_getitem)
    path = tmp_path / "star.fits"
    write_star_image(path, 120, 150)
    with monkeypatch.context() as m:
        m.setattr(
            fits.PrimaryHDU, "data", property(lambda self: pytest.fail("whole image read"))
        )
        read_cutout(path, 120, 150)
    half = CUTOUT_SIZE // 2
    rows, columns = slice(150 - half, 150 + half + 1), slice(120 - half, 120 + half + 1)
    assert asked[0] == (rows, columns)
    # astropy then reads the square a row at a time, and never more.
    assert all(key[1] == columns and rows.start <= key[0] < rows.stop for key in asked[1:])


def test_read_cutout_of_a_gzipped_image(tmp_path):
    """
    A gzipped image gives the same cutout as the plain one, star in the
    middle and edge clipped alike, though its rows are read full width.
    """
    import gzip

    plain = tmp_path / "star.fits"
    write_star_image(plain, 3, 150)
    zipped = tmp_path / "star.fits.gz"
    zipped.write_bytes(gzip.compress(plain.read_bytes()))
    expected, x, y = read_cutout(plain, 3, 150)
    cutout, zx, zy = read_cutout(zipped, 3, 150)
    np.testing.assert_array_equal(cutout, expected)
    assert (zx, zy) == (x, y)
    assert cutout[CUTOUT_SIZE // 2, CUTOUT_SIZE // 2] == 30000


def test_read_cutout_at_the_edge_of_the_image(tmp_path):
    """
    A star 3 pixels from the left edge and 4 from the top still ends up in
    the middle of the cutout; the part of the square off the image is NaN,
    and only the part on it is read.
    """
    path = tmp_path / "edge.fits"
    data = np.full(IMAGE_SHAPE, 1000.0, dtype=np.float32)
    data[295, 3] = 30000
    fits.PrimaryHDU(data).writeto(path)
    cutout, x, y = read_cutout(path, 3, 295)
    half = CUTOUT_SIZE // 2
    assert cutout[half, half] == 30000
    assert (x, y) == (half, half)
    # Columns left of x = 0 and rows above y = 299 are off the image.
    assert np.isnan(cutout[:, : half - 3]).all()
    assert np.isnan(cutout[half + 5 :, :]).all()
    assert np.isfinite(cutout[: half + 5, half - 3 :]).all()


def test_read_cutout_star_off_the_image_or_no_image(tmp_path):
    """
    A star whose position is off the image gives no cutout, and so does a
    file with no 2-D image; a 2-D image after an empty primary HDU is found.
    """
    path = tmp_path / "star.fits"
    write_star_image(path, 120, 150)
    assert read_cutout(path, -5, 150)[0] is None
    assert read_cutout(path, 120, 300)[0] is None
    table_only = tmp_path / "table.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(Table({"a": [1]}))]).writeto(table_only)
    assert read_cutout(table_only, 1, 1)[0] is None
    extension = tmp_path / "extension.fits"
    image = np.zeros((50, 60), dtype=np.float32)
    image[20, 30] = 5
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image)]).writeto(extension)
    cutout, _, _ = read_cutout(extension, 30, 20)
    assert cutout[CUTOUT_SIZE // 2, CUTOUT_SIZE // 2] == 5


def test_cutout_png_is_zoomed_flipped_and_levelled():
    """
    The PNG is the cutout blown up by the zoom, without smoothing, with the
    first row at the bottom: the star is white in the middle square, the
    pixel above the star in the image is above it in the picture, the sky
    is black, and off-image pixels have their own colour.
    """
    cutout = np.full((CUTOUT_SIZE, CUTOUT_SIZE), 1000.0, dtype=np.float32)
    half = CUTOUT_SIZE // 2
    cutout[half, half] = 30000
    cutout[half + 10, half] = 15000
    cutout[:, :5] = np.nan
    pixels = png_pixels(cutout_png(cutout, half, half))
    assert pixels.shape == (CUTOUT_SIZE * CUTOUT_ZOOM, CUTOUT_SIZE * CUTOUT_ZOOM, 3)
    star = pixels[half * CUTOUT_ZOOM : (half + 1) * CUTOUT_ZOOM, half * CUTOUT_ZOOM : (half + 1) * CUTOUT_ZOOM]
    assert (star == 255).all()
    # The fainter pixel, at a larger y, is 10 pixels higher up the picture,
    # and nothing is 10 pixels lower down.
    column = half * CUTOUT_ZOOM
    assert 0 < pixels[(half - 10) * CUTOUT_ZOOM, column, 0] < 255
    assert pixels[(half + 10) * CUTOUT_ZOOM, column, 0] == 0
    assert (pixels[0, 20] == 0).all()
    assert tuple(pixels[0, 0]) == OFF_IMAGE_COLOR


def test_cutout_png_draws_the_aperture():
    """
    A radius draws a coloured circle of that radius, in image pixels,
    around the star; without one, the picture is grey only.
    """
    cutout = np.full((CUTOUT_SIZE, CUTOUT_SIZE), 1000.0)
    cutout[30, 30] = 5000
    plain = png_pixels(cutout_png(cutout, 30, 30))
    assert (plain[..., 0] == plain[..., 1]).all()
    circled = png_pixels(cutout_png(cutout, 30, 30, radius=8))
    coloured = np.argwhere(circled[..., 0] != circled[..., 1])
    centre = (30.5 * CUTOUT_ZOOM, (CUTOUT_SIZE - 30.5) * CUTOUT_ZOOM)
    distance = np.hypot(coloured[:, 1] - centre[0], coloured[:, 0] - centre[1])
    assert distance.size and np.abs(distance - 8 * CUTOUT_ZOOM).max() < 1.5


def test_click_shows_the_star_from_its_image(photometry_folder):
    """
    Clicking a single-image point of a viewer of a photometry file shows
    the star of that row in the middle of a picture from its image file,
    the file being looked for beside the photometry file.
    """
    viewer = file_viewer(photometry_folder)
    assert viewer.cutout.layout.display != "none"
    assert viewer.cutout.layout.visibility == "hidden"
    viewer.stars.value = (1,)
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[0], mark.y[0])
    assert viewer.cutout.layout.visibility == "visible"
    pixels = png_pixels(viewer.cutout.value)
    half = CUTOUT_SIZE // 2
    middle = pixels[half * CUTOUT_ZOOM + 1, half * CUTOUT_ZOOM + 1]
    assert (middle == 255).all()
    assert "not found" not in point_text(viewer)


def test_click_on_a_star_at_the_edge(photometry_folder):
    """
    A star near the corner of its image is still in the middle of the
    picture, with the part off the image in its own colour.
    """
    viewer = file_viewer(photometry_folder)
    viewer.stars.value = (2,)
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[0], mark.y[0])
    pixels = png_pixels(viewer.cutout.value)
    half = CUTOUT_SIZE // 2
    assert (pixels[half * CUTOUT_ZOOM + 1, half * CUTOUT_ZOOM + 1] == 255).all()
    assert tuple(pixels[0, 0]) == OFF_IMAGE_COLOR


def test_missing_image_says_so_and_shows_nothing(photometry_folder):
    """
    A point whose image file is not beside the photometry file shows no
    picture, and the click text says the image was not found; clicking a
    point whose image is there afterwards shows it again.
    """
    viewer = file_viewer(photometry_folder)
    viewer.stars.value = (1,)
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[2], mark.y[2])
    assert point_text(viewer).endswith(
        "; file image-2.fits (image not found beside the photometry file)"
    )
    assert viewer.cutout.layout.visibility == "hidden"
    assert viewer.cutout.value == b""
    click(viewer, mark.x[0], mark.y[0])
    assert viewer.cutout.layout.visibility == "visible"


def test_binned_point_and_redraw_hide_the_picture(photometry_folder):
    """
    A binned point is several images, so clicking it shows no picture,
    and takes away the one shown before; redrawing the plot hides it too.
    """
    viewer = file_viewer(photometry_folder)
    viewer.stars.value = (1,)
    viewer.bin_minutes.value = 60
    faded, binned = [m for m in viewer.figure.marks if type(m).__name__ == "Scatter"]
    click(viewer, faded.x[0], faded.y[0])
    assert viewer.cutout.layout.visibility == "visible"
    click(viewer, binned.x[0], binned.y[0])
    assert viewer.cutout.layout.visibility == "hidden"
    click(viewer, faded.x[0], faded.y[0])
    assert viewer.cutout.layout.visibility == "visible"
    viewer.bin_minutes.value = 0
    assert viewer.cutout.layout.visibility == "hidden"
    assert viewer.cutout.value == b""


def test_no_picture_for_a_table_in_memory(table, source_list):
    """
    A viewer given a table rather than a file has no folder to look for
    images in, so the picture is left out of the layout and a click on a
    point with a file name shows none and says nothing about it.
    """
    table["file"] = [f"image-{row}.fits" for row in range(len(table))]
    table["xcenter"] = 10 * u.pix
    table["ycenter"] = 10 * u.pix
    viewer = LightCurveViewer(table, source_list)
    assert viewer.cutout.layout.display == "none"
    mark = viewer.figure.marks[0]
    click(viewer, mark.x[0], mark.y[0])
    assert viewer.cutout.layout.visibility == "hidden"
    assert point_text(viewer).endswith(".fits")


def test_picture_keeps_its_place_and_size(photometry_folder):
    """
    The picture has a fixed size and is hidden rather than removed, so
    nothing moves when it comes and goes; it sits beside the readouts and
    buttons, which keep their room, and goes under them when the plot is
    too narrow for both (the row wraps).
    """
    viewer = file_viewer(photometry_folder)
    side = f"{CUTOUT_SIZE * CUTOUT_ZOOM}px"
    assert (viewer.cutout.layout.width, viewer.cutout.layout.height) == (side, side)
    assert viewer.cutout.layout.flex == "0 0 auto"
    row = viewer.plot.children[1]
    assert row.layout.flex_flow == "row wrap"
    assert viewer.readouts.layout.flex == "1 1 310px"
    assert viewer.readouts.layout.justify_content == "space-between"


def lines(viewer):
    """The error bar marks on the plot."""
    return [m for m in viewer.figure.marks if type(m).__name__ == "Lines"]


def crosses(viewer):
    """The marks of excluded points on the plot."""
    return [m for m in viewer.figure.marks if type(m).__name__ == "Scatter" and m.marker == "cross"]


def one_star_viewer(errors=None):
    """
    A viewer of star 3 in V, six images 0.01 day (14.4 minutes) apart, as
    instrumental magnitudes against hours since the first image, so that
    a 30 minute bin holds images 0-2 and the next one images 3-5. The
    errors of the six images can be given.
    """
    table = make_table()
    rows = np.flatnonzero((table["star_id"] == 3) & (table["passband"] == "V"))
    if errors is not None:
        table["mag_error"][rows] = errors
    viewer = LightCurveViewer(table)
    viewer.passband.value = "V"
    viewer.stars.value = (3,)
    viewer.x_axis.value = "Hours since first image"
    return viewer, table, rows


def test_excluding_a_point_leaves_it_out_of_the_bin():
    """
    Known answer: after the second image is excluded, the first bin is the
    mean of images 0 and 2 alone, and its error is their errors added in
    quadrature and divided by two. The second bin does not change.
    """
    viewer, table, rows = one_star_viewer(errors=[0.01, 5.0, 0.02, 0.01, 0.01, 0.01])
    viewer.bin_minutes.value = 30
    faded, binned = [m for m in scatters(viewer)]
    before = binned.y.copy()
    click(viewer, faded.x[1], faded.y[1])
    assert not viewer.exclude_point.disabled
    viewer.exclude_point.click()
    assert viewer.excluded_rows == {int(rows[1])}
    binned = scatters(viewer)[1]
    mags = np.asarray(table["mag_inst"][rows])
    assert binned.y[0] == pytest.approx((mags[0] + mags[2]) / 2)
    assert binned.y[1] == pytest.approx(before[1])
    bars = lines(viewer)[-1]
    assert bars.y[0][1] - bars.y[0][0] == pytest.approx(2 * np.hypot(0.01, 0.02) / 2)


def test_excluded_point_is_a_grey_cross_with_no_error_bar_and_says_so():
    """
    An excluded point is drawn as a grey cross, at its own place, and no
    error bar is drawn for it, binned or not; its huge error no longer
    stretches the y axis. Clicking it says it is excluded and offers to
    put it back.
    """
    viewer, table, rows = one_star_viewer(errors=[0.01, 5.0, 0.01, 0.01, 0.01, 0.01])
    mark = scatters(viewer)[0]
    x, y = mark.x[1], mark.y[1]
    assert viewer.y_scale.max - viewer.y_scale.min > 10
    click(viewer, x, y)
    viewer.exclude_point.click()
    (cross,) = crosses(viewer)
    assert cross.colors == ["gray"]
    assert (list(cross.x), list(cross.y)) == ([x], [y])
    assert len(scatters(viewer)[0].x) == 5
    assert all(len(bars.x) == 5 for bars in lines(viewer))
    assert viewer.y_scale.max - viewer.y_scale.min < 1
    assert viewer.y_scale.min < y < viewer.y_scale.max
    click(viewer, x, y)
    assert point_text(viewer).endswith("; excluded from the averages")
    assert point_text(viewer).startswith("  3, excluded: ")
    assert viewer.exclude_point.description == "Include point"
    viewer.bin_minutes.value = 30
    (cross,) = crosses(viewer)
    assert (list(cross.x), list(cross.y)) == ([x], [y])
    faded_bars = lines(viewer)[0]
    assert len(faded_bars.x) == 5


def test_exclude_then_include_restores_the_numbers():
    """
    Excluding a point and then including it again, with the same button,
    gives back exactly the binned values and errors from before, and the
    point stays selected throughout, with the button saying what it will do.
    """
    viewer, table, rows = one_star_viewer()
    viewer.bin_minutes.value = 30
    before = [m.y.copy() for m in viewer.figure.marks]
    faded = scatters(viewer)[0]
    click(viewer, faded.x[4], faded.y[4])
    viewer.exclude_point.click()
    assert viewer.exclude_point.description == "Include point"
    assert crosses(viewer)[0].selected == [0]
    assert viewer.point_readout.layout.visibility == "visible"
    viewer.exclude_point.click()
    assert viewer.excluded_rows == set()
    assert viewer.exclude_point.description == "Exclude point"
    assert scatters(viewer)[0].selected == [4]
    after = [m.y for m in viewer.figure.marks]
    assert len(after) == len(before)
    for a, b in zip(after, before):
        np.testing.assert_array_equal(a, b)


def test_exclusions_survive_quantity_and_bin_changes():
    """
    An exclusion is of a row of the table, so it is still there after the
    quantity and the bin width are changed: the point is still a cross, and
    still left out of the bin it falls in.
    """
    viewer, table, rows = one_star_viewer()
    mark = scatters(viewer)[0]
    click(viewer, mark.x[0], mark.y[0])
    viewer.exclude_point.click()
    viewer.quantity.value = "Relative flux"
    viewer.bin_minutes.value = 60
    (cross,) = crosses(viewer)
    assert len(cross.x) == 1
    binned = scatters(viewer)[1]
    flux, _ = quantity_values(table[table["passband"] == "V"], "Relative flux")
    in_v = np.flatnonzero(table["passband"] == "V")
    star = flux[np.isin(in_v, rows)]
    # A 60 minute bin holds images 0-4; image 0 is left out.
    assert binned.y[0] == pytest.approx(star[1:5].mean())
    assert viewer.excluded_rows == {int(rows[0])}


def test_include_all_puts_every_point_back():
    """
    "Include all points" empties the exclusions and redraws without
    crosses; it is disabled when nothing is excluded.
    """
    viewer, table, rows = one_star_viewer()
    assert viewer.include_all.disabled
    for k in (0, 3):
        mark = scatters(viewer)[0]
        click(viewer, mark.x[k], mark.y[k])
        viewer.exclude_point.click()
    assert len(crosses(viewer)[0].x) == 2
    assert not viewer.include_all.disabled
    viewer.include_all.click()
    assert viewer.excluded_rows == set()
    assert crosses(viewer) == []
    assert viewer.include_all.disabled
    assert len(scatters(viewer)[0].x) == 6


def test_exclude_button_disabled_without_a_single_image_point():
    """
    The exclude button starts disabled, is enabled by a click on a single
    image, and disabled again by a click on a binned point, which is several
    images, or by a redraw, which clears the selection.
    """
    viewer, table, rows = one_star_viewer()
    assert viewer.exclude_point.disabled
    viewer.bin_minutes.value = 30
    faded, binned = scatters(viewer)
    click(viewer, faded.x[0], faded.y[0])
    assert not viewer.exclude_point.disabled
    click(viewer, binned.x[1], binned.y[1])
    assert viewer.exclude_point.disabled
    click(viewer, faded.x[0], faded.y[0])
    viewer.bin_minutes.value = 20
    assert viewer.exclude_point.disabled


def test_excluding_every_point_of_a_star():
    """
    Excluding all six images of a star, binned, leaves six crosses and no
    bins, and nothing fails.
    """
    viewer, table, rows = one_star_viewer()
    viewer.bin_minutes.value = 30
    viewer.excluded_rows = {int(r) for r in rows}
    viewer.bin_minutes.value = 60
    assert len(crosses(viewer)[0].x) == 6
    assert len(scatters(viewer)[1].x) == 0


def test_bin_points_can_be_told_where_the_bins_start():
    """
    Known answer: points at 0, 9, 21 and 31 minutes, binned 20 minutes
    wide from their first point, make bins of (0, 9) and (21, 31); told to
    start 15 minutes earlier, they make bins of (0), (9, 21) and (31). No
    point is on the edge of a bin.
    """
    day = 1 / (24 * 60)
    bjd = 100 + np.array([0, 9, 21, 31]) * day
    y = np.array([1.0, 2.0, 3.0, 4.0])
    keys = np.zeros(4, dtype=int)
    _, by, _, _ = bin_points(bjd, bjd, y, None, keys, 20)
    np.testing.assert_allclose(by, [1.5, 3.5])
    _, by, _, _ = bin_points(bjd, bjd, y, None, keys, 20, night_starts={0: 100 - 15 * day})
    np.testing.assert_allclose(by, [1.0, 2.5, 4.0])


def test_excluding_the_first_image_does_not_move_the_bins():
    """
    The bins start at the first image of the night even when that image is
    excluded, so the other bins keep the images they had: with 30 minute
    bins, images 3-5 are still the second bin after image 0 is left out.
    """
    viewer, table, rows = one_star_viewer()
    viewer.bin_minutes.value = 30
    before = scatters(viewer)[1].y.copy()
    faded = scatters(viewer)[0]
    click(viewer, faded.x[0], faded.y[0])
    viewer.exclude_point.click()
    after = scatters(viewer)[1].y
    mags = np.asarray(table["mag_inst"][rows])
    assert after[0] == pytest.approx(mags[1:3].mean())
    assert after[1] == before[1]


def test_bin_points_with_no_end_puts_each_night_in_one_bin():
    """
    Known answer: a bin of infinite width holds a whole night, however long
    the night is, and never two nights. Two nights of three points each give
    two bins, each the mean of its night, with the error of that mean.
    """
    bjd = np.array([100.0, 100.2, 100.4, 103.0, 103.1, 103.3])
    y = np.array([1.0, 2.0, 6.0, 10.0, 20.0, 60.0])
    err = np.array([0.3, 0.4, 1.2, 0.3, 0.4, 1.2])
    keys = np.array([7, 7, 7, 9, 9, 9])
    bx, by, berr, bkeys = bin_points(bjd, bjd, y, err, keys, np.inf)
    np.testing.assert_allclose(bx, [100.2, 309.4 / 3])
    np.testing.assert_allclose(by, [3.0, 30.0])
    # sqrt(0.09 + 0.16 + 1.44) / 3 = 1.3 / 3
    np.testing.assert_allclose(berr, [1.3 / 3, 1.3 / 3])
    assert list(bkeys) == [7, 9]


def test_one_point_per_night_box_averages_each_night():
    """
    Ticking "One point per night" plots one point for each night of each
    star, the mean of that night, whatever the bin width says; the width box
    is greyed out while it is ticked, and comes back when it is not.
    """
    table = make_two_night_table()
    viewer = LightCurveViewer(table)
    viewer.stars.value = (1,)
    viewer.bin_minutes.value = 20
    viewer.whole_night.value = True
    assert viewer.bin_minutes.disabled
    night_marks = [m for m in scatters(viewer) if m.display_legend]
    # All nights are on the plot, so each night is a mark of its own.
    assert [len(m.y) for m in night_marks] == [1, 1]
    # Each night's magnitudes are 15.0, 15.1, ..., 15.5.
    assert [m.y[0] for m in night_marks] == pytest.approx([15.25, 15.25])
    viewer.whole_night.value = False
    assert not viewer.bin_minutes.disabled
    assert sum(len(m.y) for m in scatters(viewer) if m.display_legend) > 2


def test_no_night_box_or_save_button_without_times(table):
    """
    A night is a bin of time, so a table with no bjd column has neither the
    "One point per night" box nor the button that saves a night.
    """
    table.remove_column("bjd")
    viewer = LightCurveViewer(table)
    assert viewer.whole_night not in viewer.controls.children
    assert viewer.save_row.layout.display == "none"
    with_times = LightCurveViewer(make_table())
    assert with_times.whole_night in with_times.controls.children
    assert with_times.save_row.layout.display != "none"


def make_measurement_table():
    """
    Two stars in V and R on one night, four images each, with every quantity
    that can be saved, image file names and positions.

    Star 1 in V is the one the tests measure: its calibrated magnitudes are
    12.0, 12.1, 12.5 and 13.0 with errors 0.03, 0.04, 0.12 and 0.05, its
    instrumental magnitudes three more than those, and its relative fluxes
    3.0, 3.1, 3.5 and 9.0. The other star and passband have other values, so
    a mix-up shows. The fourth image is the one the tests leave out.
    """
    rows = []
    for passband, band_shift in (("V", 0.0), ("R", 1.0)):
        for star in (1, 2):
            shift = band_shift + (star - 1) * 0.5
            for k in range(4):
                rows.append(
                    (
                        star,
                        passband,
                        2460001.4 + k * 0.01 + band_shift * 0.001,
                        (12.0, 12.1, 12.5, 13.0)[k] + shift,
                        (0.03, 0.04, 0.12, 0.05)[k],
                        (15.0, 15.1, 15.5, 16.0)[k] + shift,
                        0.01,
                        (3.0, 3.1, 3.5, 9.0)[k] + shift,
                        0.02,
                        f"image-{passband}-{k}.fits",
                        150.0 + star,
                        40.0 + star,
                    )
                )
    table = QTable(
        rows=rows,
        names=[
            "star_id", "passband", "bjd", "mag_cal", "mag_cal_error", "mag_inst", "mag_error",
            "relative_flux", "relative_flux_error", "file", "ra", "dec",
        ],
    )
    table["ra"].unit = u.deg
    table["dec"].unit = u.deg
    return table


# The night of `make_measurement_table`, and the name of the file its saved
# measurements go in when the photometry file is photometry.ecsv.
NIGHT = "2023-02-25"
NIGHT_FILE = f"photometry-{NIGHT}-night-measurements.ecsv"


def night_viewer(photometry, source_list=None, quantity="Calibrated magnitude"):
    """
    A viewer of star 1 in V with "One point per night" ticked.

    ``photometry`` is a table or the path of a photometry file; a file is
    read as a plain table.
    """
    if isinstance(photometry, Table):
        viewer = LightCurveViewer(photometry, source_list)
    else:
        from unittest import mock

        with mock.patch("stellarphot.PhotometryData.read", QTable.read):
            viewer = LightCurveViewer(photometry, source_list)
    viewer.passband.value = "V"
    viewer.stars.value = (1,)
    viewer.quantity.value = quantity
    viewer.whole_night.value = True
    return viewer


def night_point(viewer):
    """The mark of the averaged points on the plot (not the faded single images)."""
    return [m for m in scatters(viewer) if m.display_legend][0]


def click_night(viewer):
    """Click the point that is the average of the night."""
    mark = night_point(viewer)
    click(viewer, mark.x[0], mark.y[0])


def exclude_image(viewer, i):
    """Click single image ``i`` of the star on the plot and exclude it."""
    faded = scatters(viewer)[0]
    click(viewer, faded.x[i], faded.y[i])
    viewer.exclude_point.click()


def status_text(viewer):
    """What the viewer says about the last save, without the HTML around it."""
    return re.sub("<[^>]*>", "", viewer.save_status.value)


@pytest.fixture
def measurement_file(tmp_path):
    """The path of a photometry file holding `make_measurement_table`."""
    path = tmp_path / "photometry.ecsv"
    make_measurement_table().write(path)
    return path


def test_night_measurement_known_answer():
    """
    Known answer for the averages that are saved: of calibrated magnitudes
    12.0, 12.1 and 12.5 with errors 0.03, 0.04 and 0.12, the mean is 12.2,
    its error sqrt(0.03^2 + 0.04^2 + 0.12^2) / 3 = 0.13 / 3, and the scatter
    sqrt((0.2^2 + 0.1^2 + 0.3^2) / 2) = sqrt(0.07). The relative flux is
    averaged as it is in the file (3.2), not scaled to a median of 1.
    """
    table = make_measurement_table()
    result = night_measurement(table, np.array([0, 1, 2]))
    assert result["mag_cal"] == pytest.approx(12.2)
    assert result["mag_cal_error"] == pytest.approx(0.13 / 3)
    assert result["mag_cal_scatter"] == pytest.approx(np.sqrt(0.07))
    assert result["mag_cal_n"] == 3
    assert result["mag_inst"] == pytest.approx(15.2)
    assert result["mag_inst_error"] == pytest.approx(0.01 / np.sqrt(3))
    assert result["relative_flux"] == pytest.approx(3.2)
    assert result["relative_flux_scatter"] == pytest.approx(np.sqrt(0.07))
    assert result["relative_flux_n"] == 3


def test_night_measurement_with_values_missing():
    """
    An image with no value of a quantity is left out of that quantity alone,
    and counted out of its n; one image is a mean with no scatter; a missing
    error makes the error of the mean NaN, as it does for a plotted bin; and
    a quantity the table does not have at all is NaN with an n of 0.
    """
    table = make_measurement_table()
    table["mag_cal"][1] = np.nan
    table["mag_error"][2] = np.nan
    table.remove_columns(["relative_flux", "relative_flux_error"])
    result = night_measurement(table, np.array([0, 1, 2]))
    assert result["mag_cal"] == pytest.approx(12.25)
    assert result["mag_cal_error"] == pytest.approx(np.hypot(0.03, 0.12) / 2)
    assert result["mag_cal_n"] == 2
    assert result["mag_inst_n"] == 3
    assert np.isnan(result["mag_inst_error"])
    assert np.isnan(result["relative_flux"]) and result["relative_flux_n"] == 0
    one = night_measurement(table, np.array([0]))
    assert one["mag_cal"] == pytest.approx(12.0)
    assert one["mag_cal_error"] == pytest.approx(0.03)
    assert np.isnan(one["mag_cal_scatter"])


def saved_rows(photometry_path, night=NIGHT):
    """
    The table of measurements saved for ``night`` beside the photometry file
    at ``photometry_path``, read back from its file.
    """
    name = f"{photometry_path.stem}-{night}-night-measurements.ecsv"
    return Table.read(photometry_path.with_name(name), format="ascii.ecsv")


def test_save_button_is_only_for_the_point_of_a_night():
    """
    The save button is off until the point of a whole night is clicked: a
    single image does not switch it on, nor does a bin of a few minutes, and
    it goes off again when the plot is redrawn and the point is no longer
    selected.
    """
    viewer = night_viewer(make_measurement_table())
    assert viewer.save_measurement.disabled
    faded = scatters(viewer)[0]
    click(viewer, faded.x[0], faded.y[0])
    assert viewer.save_measurement.disabled
    click_night(viewer)
    assert not viewer.save_measurement.disabled
    viewer.error_bars.value = False
    assert viewer.save_measurement.disabled
    viewer.whole_night.value = False
    viewer.bin_minutes.value = 20
    click_night(viewer)
    assert viewer.save_measurement.disabled


def test_night_of_one_image_can_be_saved(tmp_path):
    """
    When a night has only one image of the star, that image and the point of
    the night are at the same place on the plot. A click there picks both:
    the night can be saved, and the image can still be excluded.
    """
    table = make_measurement_table()
    star_in_v = (table["star_id"] == 1) & (table["passband"] == "V")
    table = table[~star_in_v | (table["file"] == "image-V-0.fits")]
    path = tmp_path / "photometry.ecsv"
    table.write(path)
    viewer = night_viewer(path)
    click_night(viewer)
    assert not viewer.save_measurement.disabled
    assert not viewer.exclude_point.disabled
    assert "image-V-0.fits" in point_text(viewer)
    viewer.save_measurement.click()
    (row,) = saved_rows(path)
    assert row["n_images"] == 1
    assert row["mag_cal"] == pytest.approx(12.0)


def test_save_is_of_the_star_shown_when_two_stars_are_at_one_place(tmp_path):
    """
    With one image each, two stars shown as relative flux are both exactly
    1 at the same time, so every point is at the same place. A click there
    shows star 1, and it is star 1 that is saved, not the other star, whose
    point of the night is at that place too.
    """
    table = make_measurement_table()
    path = tmp_path / "photometry.ecsv"
    table[table["file"] == "image-V-0.fits"].write(path)
    viewer = night_viewer(path, quantity="Relative flux")
    viewer.stars.value = (1, 2)
    click_night(viewer)
    assert "1, single image" in point_text(viewer)
    viewer.save_measurement.click()
    assert list(saved_rows(path)["star_id"]) == [1]


def test_image_that_is_not_on_the_plot_is_not_in_the_saved_average(tmp_path):
    """
    Plotted against airmass, an image with no airmass is not on the plot,
    so it is not in the point of the night that is clicked either. The
    saved average is of the same images as that point: 12.2 from three
    images, not 12.4 from four.
    """
    table = make_measurement_table()
    table["airmass"] = np.linspace(1.1, 1.3, len(table))
    table["airmass"][3] = np.nan
    path = tmp_path / "photometry.ecsv"
    table.write(path)
    viewer = night_viewer(path)
    viewer.x_axis.value = "Airmass"
    click_night(viewer)
    assert "Calibrated magnitude = 12.2000" in point_text(viewer)
    viewer.save_measurement.click()
    (row,) = saved_rows(path)
    assert row["mag_cal"] == pytest.approx(12.2)
    assert (row["n_images"], row["n_excluded"]) == (3, 0)


def test_no_save_for_images_whose_night_cannot_be_told():
    """
    Images with nothing in the night column of the photometry file are
    averaged into one point that is of no night, so there is no date to name
    a file after: the save button stays off when that point is clicked.
    """
    table = make_measurement_table()
    table["night"] = np.nan
    viewer = night_viewer(table)
    click_night(viewer)
    assert "Calibrated magnitude" in point_text(viewer)
    assert viewer.save_measurement.disabled


def test_saved_measurement_is_what_the_plot_shows(measurement_file):
    """
    The calibrated magnitude and error that are saved are the ones read off
    the plot by clicking the point of the night (12.2 +- 0.0433 once the
    fourth image is excluded), and the row says which star, passband, night
    and position they are of, how many images went in, and which image file
    was left out.
    """
    source_list = Table({"star_id": [1, 2], "marker name": ["Supernova", "check"]})
    viewer = night_viewer(measurement_file, source_list)
    exclude_image(viewer, 3)
    click_night(viewer)
    assert "Calibrated magnitude = 12.2000 \u00b1 0.0433" in point_text(viewer)
    viewer.save_measurement.click()
    (row,) = saved_rows(measurement_file)
    assert row["mag_cal"] == pytest.approx(12.2)
    assert row["mag_cal_error"] == pytest.approx(0.13 / 3)
    assert row["mag_cal_scatter"] == pytest.approx(np.sqrt(0.07))
    assert (row["star_id"], row["star_name"], row["passband"]) == (1, "Supernova", "V")
    assert row["night"] == NIGHT
    assert (row["ra"], row["dec"]) == (151.0, 41.0)
    assert row["bjd"] == pytest.approx(2460001.41)
    assert (row["n_images"], row["n_excluded"]) == (3, 1)
    assert row["excluded_files"] == "image-V-3.fits"
    assert row["mag_cal_n"] == 3


def test_saved_measurement_is_not_scaled_or_offset(measurement_file):
    """
    Whatever is on the plot, the values saved are those in the file. The
    plot here shows relative flux scaled to a median of 1, with star 1 moved
    by the offset slider; the saved relative flux is still the mean of 3.0,
    3.1, 3.5 and 9.0, and the magnitudes are saved as well. Scaled values
    would be about 1 in every student's table, and useless once combined.
    """
    viewer = night_viewer(measurement_file, quantity="Relative flux")
    viewer.stars.value = (2, 1)
    viewer.offset.value = 0.5
    # Star 1 is the second star plotted, so the second mark with a legend.
    mark = [m for m in scatters(viewer) if m.display_legend][1]
    click(viewer, mark.x[0], mark.y[0])
    viewer.save_measurement.click()
    (row,) = saved_rows(measurement_file)
    assert row["star_id"] == 1
    assert row["relative_flux"] == pytest.approx(4.65)
    assert row["mag_cal"] == pytest.approx(12.4)
    assert row["mag_inst"] == pytest.approx(15.4)
    assert row["n_images"] == 4 and row["n_excluded"] == 0


def test_position_is_saved_in_degrees():
    """
    The position saved is in degrees whatever the unit of the column: a
    right ascension of 10 hours is saved as 150 degrees, whether the table
    keeps its units on each value (a QTable) or only on the column (a plain
    Table). A table with no position gives NaN, not an error.
    """
    table = make_measurement_table()
    table["ra"] = np.full(len(table), 10.0) * u.hourangle
    table.remove_column("dec")
    viewer = night_viewer(table)
    row = viewer.measurement_row(1, viewer._night_keys[0])
    assert row["ra"] == pytest.approx(150.0)
    assert np.isnan(row["dec"])
    plain = night_viewer(Table(table))
    assert plain.measurement_row(1, plain._night_keys[0])["ra"] == pytest.approx(150.0)


def test_missing_position_is_saved_as_nan():
    """
    A position that is masked in the photometry table is saved as NaN, not
    as whatever number happens to lie under the mask.
    """
    table = Table(make_measurement_table(), masked=True)
    table["ra"].mask = True
    viewer = night_viewer(table)
    row = viewer.measurement_row(1, viewer._night_keys[0])
    assert np.isnan(row["ra"])
    assert row["dec"] == 41.0


def test_position_that_is_not_a_number_does_not_raise(tmp_path):
    """
    A photometry file whose position is text cannot be saved from, and the
    click on the save button says so instead of raising.
    """
    table = make_measurement_table()
    table.replace_column("ra", ["10:04:00"] * len(table))
    path = tmp_path / "photometry.ecsv"
    table.write(path)
    viewer = night_viewer(path)
    click_night(viewer)
    viewer.save_measurement.click()
    assert status_text(viewer).startswith(f"Not saved in {NIGHT_FILE}: ")
    assert [found.name for found in tmp_path.iterdir()] == ["photometry.ecsv"]


def test_saving_a_night_again_replaces_it(measurement_file):
    """
    One row per star, passband and night: saving the same night again after
    excluding an image replaces the earlier row, while another passband
    adds a row. The rows are kept in order of star, then passband.
    """
    viewer = night_viewer(measurement_file)
    click_night(viewer)
    viewer.save_measurement.click()
    assert list(saved_rows(measurement_file)["n_images"]) == [4]
    assert status_text(viewer) == f"Saved in {NIGHT_FILE}"
    exclude_image(viewer, 3)
    click_night(viewer)
    viewer.save_measurement.click()
    assert list(saved_rows(measurement_file)["n_images"]) == [3]
    assert status_text(viewer) == f"Saved in {NIGHT_FILE}, in place of the earlier one"
    viewer.passband.value = "R"
    viewer.stars.value = (1,)
    click_night(viewer)
    viewer.save_measurement.click()
    saved = saved_rows(measurement_file)
    assert [(r["passband"], r["n_images"]) for r in saved] == [("R", 4), ("V", 3)]


def test_two_viewers_keep_each_others_measurements(measurement_file):
    """
    The file of a night is read again each time a measurement is saved, so
    two viewers of the same photometry file, both opened before either
    saved, do not wipe out each other's rows.
    """
    viewer = night_viewer(measurement_file)
    other = night_viewer(measurement_file)
    click_night(viewer)
    viewer.save_measurement.click()
    other.passband.value = "R"
    other.stars.value = (1,)
    click_night(other)
    other.save_measurement.click()
    assert list(saved_rows(measurement_file)["passband"]) == ["R", "V"]


def test_table_viewer_does_not_save(tmp_path, monkeypatch):
    """
    A viewer given a table has no folder to write in: clicking save says
    the measurement was not saved and why, and writes nothing.
    """
    monkeypatch.chdir(tmp_path)
    viewer = night_viewer(make_measurement_table())
    click_night(viewer)
    viewer.save_measurement.click()
    assert status_text(viewer) == "Not saved: the viewer was given a table, not a file"
    assert list(tmp_path.iterdir()) == []


def test_measurements_are_written_beside_the_photometry_file(measurement_file):
    """
    Saving writes an ECSV file named after the photometry file and the
    night, beside the photometry file, with units, a note that the time is
    in TDB, and the name of the photometry file and of whoever saved it.
    Nothing is written until something is saved.
    """
    viewer = night_viewer(measurement_file)
    assert [path.name for path in measurement_file.parent.iterdir()] == ["photometry.ecsv"]
    click_night(viewer)
    viewer.save_measurement.click()
    saved = saved_rows(measurement_file)
    assert len(saved) == 1
    assert saved["mag_cal"].unit == u.mag and saved["mag_cal_error"].unit == u.mag
    assert saved["mag_inst_scatter"].unit == u.mag and saved["relative_flux"].unit is None
    assert saved["ra"].unit == u.deg and saved["dec"].unit == u.deg
    assert saved["bjd"].unit == u.day and "TDB" in saved["bjd"].description
    assert saved["photometry_file"][0] == "photometry.ecsv"
    assert saved["saved_by"][0] == user_name()
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", saved["saved_at"][0])
    assert status_text(viewer) == f"Saved in {NIGHT_FILE}"


def test_tables_of_different_nights_stack(measurement_file, tmp_path):
    """
    The point of the file: the tables two students save, each from their
    own night's photometry, stack into one with `astropy.table.vstack`, with
    no warning about columns that do not match, even when one photometry
    file lacks a quantity the other has, and only one of them has a star
    name and an excluded image.
    """
    from astropy.table import vstack

    first = night_viewer(measurement_file)
    click_night(first)
    first.save_measurement.click()
    other = make_measurement_table()
    other["bjd"] = other["bjd"] + 3
    other.remove_columns(["relative_flux", "relative_flux_error"])
    other_folder = tmp_path / "other"
    other_folder.mkdir()
    other_path = other_folder / "photometry.ecsv"
    other.write(other_path)
    source_list = Table({"star_id": [1, 2], "marker name": ["Supernova", "check"]})
    second = night_viewer(other_path, source_list)
    exclude_image(second, 3)
    click_night(second)
    second.save_measurement.click()
    # The second photometry file is of a night three days later, so its
    # table has another name, and both can be gathered into one folder.
    tables = [saved_rows(measurement_file), saved_rows(other_path, "2023-02-28")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stacked = vstack(tables)
    assert list(stacked["night"]) == [NIGHT, "2023-02-28"]
    assert list(stacked["mag_cal"]) == pytest.approx([12.4, 12.2])
    assert np.isnan(stacked["relative_flux"][1])
    assert list(stacked["star_name"].filled("")) == ["", "Supernova"]
    assert list(stacked["excluded_files"].filled("")) == ["", "image-V-3.fits"]


def test_measurement_file_that_cannot_be_read_is_left_alone(measurement_file):
    """
    If the file of a night's measurements is damaged, saving that night
    says the measurement was not saved, names the file, and does not write
    over it: whatever is in it may be all there is of somebody's work.
    """
    saved_path = measurement_file.with_name(NIGHT_FILE)
    saved_path.write_text("not a table at all <b>")
    viewer = night_viewer(measurement_file)
    click_night(viewer)
    viewer.save_measurement.click()
    assert status_text(viewer).startswith(f"Not saved in {NIGHT_FILE}: ")
    assert saved_path.read_text() == "not a table at all <b>"


def test_failure_to_write_is_said_not_raised(measurement_file, monkeypatch):
    """
    When a file cannot be written (a full or read-only disk), the click
    does not raise and the status says why, for a measurement and for an
    excluded point alike. The point is left out all the same, for as long
    as the viewer lasts.
    """
    viewer = night_viewer(measurement_file)

    def fail(table, *args, **kwargs):
        raise OSError("disk is full")

    monkeypatch.setattr(Table, "write", fail)
    click_night(viewer)
    viewer.save_measurement.click()
    assert status_text(viewer) == f"Not saved in {NIGHT_FILE}: disk is full"
    exclude_image(viewer, 0)
    assert status_text(viewer) == (
        "Could not write photometry-excluded-points.ecsv: disk is full"
    )
    assert len(viewer.excluded_rows) == 1


def test_excluded_points_are_remembered(measurement_file):
    """
    Excluding a point writes it, by star, image file and night, to a file
    beside the photometry file; a new viewer of the same photometry file
    starts with the same point left out, and says so. "Include all points"
    empties the file, so the next viewer starts with none left out.
    """
    viewer = night_viewer(measurement_file)
    exclude_image(viewer, 3)
    excluded_path = measurement_file.with_name("photometry-excluded-points.ecsv")
    saved = Table.read(excluded_path, format="ascii.ecsv")
    assert saved.colnames == ["star_id", "file", "night"]
    assert [tuple(row) for row in saved] == [(1, "image-V-3.fits", NIGHT)]
    second = night_viewer(measurement_file)
    assert second.excluded_rows == viewer.excluded_rows
    assert not second.include_all.disabled
    assert len(crosses(second)) == 1
    assert status_text(second) == (
        "1 excluded point read from photometry-excluded-points.ecsv"
    )
    click_night(second)
    second.save_measurement.click()
    assert saved_rows(measurement_file)["n_excluded"][0] == 1
    second.include_all.click()
    assert len(Table.read(excluded_path, format="ascii.ecsv")) == 0
    assert night_viewer(measurement_file).excluded_rows == set()


def test_excluded_points_that_match_no_image_are_kept(measurement_file):
    """
    The file of excluded points names each point by star and image file,
    not by its row in the photometry table, so it still fits after the
    photometry has been run again: here the rows of the table are reversed
    and one named image is no longer in it. The point that is still there
    is left out. The one that is not is counted in what the viewer says and
    stays in the file when it is next written, in case the image comes back.
    """
    viewer = night_viewer(measurement_file)
    exclude_image(viewer, 3)
    exclude_image(viewer, 0)
    table = make_measurement_table()
    table = table[table["file"] != "image-V-0.fits"][::-1]
    table.write(measurement_file, overwrite=True)
    second = night_viewer(measurement_file)
    (row,) = second.excluded_rows
    assert (table["star_id"][row], table["file"][row]) == (1, "image-V-3.fits")
    assert status_text(second) == (
        "1 excluded point read from photometry-excluded-points.ecsv; "
        "1 more in that file is of no image in this photometry file"
    )
    second.include_all.click()
    excluded_path = measurement_file.with_name("photometry-excluded-points.ecsv")
    saved = Table.read(excluded_path, format="ascii.ecsv")
    assert [tuple(row) for row in saved] == [(1, "image-V-0.fits", NIGHT)]


def test_excluded_point_is_of_the_night_it_was_excluded_on(tmp_path):
    """
    A photometry file of two nights can name an image of each night alike.
    An image excluded on the first night is still the one left out when the
    file is opened again, not the image of the same name on the later night.
    """
    path = make_two_night_measurement_file(tmp_path, same_names=True)
    viewer = night_viewer(path)
    exclude_image(viewer, 3)
    (row,) = viewer.excluded_rows
    assert viewer.table["bjd"][row] < 2460002
    second = night_viewer(path)
    assert second.excluded_rows == {row}


def test_excluded_point_of_no_night_is_remembered(tmp_path):
    """
    An excluded image whose night cannot be told is written with no night,
    which is read back from the file as missing; it is still the image left
    out when the photometry file is opened again.
    """
    table = make_measurement_table()
    table["night"] = np.nan
    path = tmp_path / "photometry.ecsv"
    table.write(path)
    viewer = night_viewer(path)
    exclude_image(viewer, 3)
    assert len(viewer.excluded_rows) == 1
    assert night_viewer(path).excluded_rows == viewer.excluded_rows


def test_excluded_points_file_that_cannot_be_read_is_left_alone(measurement_file):
    """
    A damaged file of excluded points does not stop the viewer opening; it
    says so, starts with nothing left out, and does not write over the file
    when a point is excluded.
    """
    excluded_path = measurement_file.with_name("photometry-excluded-points.ecsv")
    excluded_path.write_text("garbage")
    viewer = night_viewer(measurement_file)
    assert "Could not read photometry-excluded-points.ecsv" in status_text(viewer)
    assert viewer.excluded_rows == set()
    exclude_image(viewer, 3)
    assert len(viewer.excluded_rows) == 1
    assert excluded_path.read_text() == "garbage"


def test_table_viewer_writes_no_exclusion_file(tmp_path, monkeypatch):
    """
    A viewer given a table, not a file, has nowhere to remember excluded
    points, and writes nothing, in the working folder or anywhere else.
    """
    monkeypatch.chdir(tmp_path)
    viewer = night_viewer(make_measurement_table())
    exclude_image(viewer, 3)
    assert len(viewer.excluded_rows) == 1
    assert list(tmp_path.iterdir()) == []


def test_user_name_is_the_hub_user(monkeypatch):
    """
    On a JupyterHub the name saved with a measurement is the hub user, which
    is what tells students apart; off a hub it is the login name.
    """
    monkeypatch.setenv("JUPYTERHUB_USER", "a-student")
    assert user_name() == "a-student"
    monkeypatch.delenv("JUPYTERHUB_USER")
    import getpass

    assert user_name() == getpass.getuser()


def test_save_status_goes_when_the_plot_changes(measurement_file):
    """
    "Saved" is about the plot as it was when the button was clicked. Once an
    image is excluded, or anything else redraws the plot, the saved row may
    no longer match, so the word is hidden rather than left to mislead. The
    note that excluded points were read from a file, made as the viewer
    opens, is still showing once the viewer has been drawn.
    """
    viewer = night_viewer(measurement_file)
    click_night(viewer)
    viewer.save_measurement.click()
    assert viewer.save_status.layout.visibility == "visible"
    exclude_image(viewer, 3)
    assert viewer.save_status.layout.visibility == "hidden"
    from unittest import mock

    with mock.patch("stellarphot.PhotometryData.read", QTable.read):
        fresh = LightCurveViewer(measurement_file)
    assert fresh.save_status.layout.visibility == "visible"
    assert "1 excluded point read" in status_text(fresh)


def make_two_night_measurement_file(folder, same_names=False):
    """
    Write a photometry file of two nights, `make_measurement_table` and the
    same three days later, as photometry.ecsv in ``folder``; return its
    path. The images of the later night have names of their own unless
    ``same_names`` is true.
    """
    from astropy.table import vstack

    first = make_measurement_table()
    second = make_measurement_table()
    second["bjd"] = second["bjd"] + 3
    if not same_names:
        second["file"] = [name.replace("image", "later") for name in second["file"]]
    path = folder / "photometry.ecsv"
    vstack([first, second]).write(path)
    return path


def test_each_night_has_a_file_of_its_own(tmp_path):
    """
    A photometry file of two nights gives two files of measurements, one
    per night, each holding only its own night. The date is in the name
    because photometry files tend to all have the same name, one in the
    folder of each night; with it, the tables students save can be gathered
    into one folder without one taking the place of another.
    """
    path = make_two_night_measurement_file(tmp_path)
    viewer = night_viewer(path)
    # Every night is on the plot, so each night is a mark of its own.
    for mark in [m for m in scatters(viewer) if m.display_legend]:
        click(viewer, mark.x[0], mark.y[0])
        viewer.save_measurement.click()
    for night in (NIGHT, "2023-02-28"):
        assert list(saved_rows(path, night)["night"]) == [night]


def test_bin_spread_gives_the_extent_and_scatter_of_each_bin():
    """
    Known answer: images every 4 minutes in 10-minute bins of 3, 2 and 1
    images. Each bin runs from the x of its first image to the x of its
    last (x here is twice the minutes, to show it is x and not the time
    that is given back), and its scatter is the sample standard deviation
    of its y: 1 for 1, 2, 3; root two for 4, 6; not a number for one image.
    """
    minutes = np.array([0, 4, 8, 12, 16, 20.0])
    bjd = 2460000.0 + minutes / (24 * 60)
    y = np.array([1.0, 2, 3, 4, 6, 6])
    keys = np.zeros(6, dtype=int)
    low, high, scatter = bin_spread(bjd, 2 * minutes, y, keys, 10)
    np.testing.assert_allclose(low, [0, 24, 40])
    np.testing.assert_allclose(high, [16, 32, 40])
    np.testing.assert_allclose(scatter[:2], [1, np.sqrt(2)])
    assert np.isnan(scatter[2])


def test_bin_spread_is_in_step_with_bin_points():
    """
    The bins come back in the order `bin_points` gives them, whatever order
    the points are in: nights are not mixed, a point with no time is in no
    bin, and a night start that is given is used. Here the second night is
    first in the arrays, and a one-day bin that starts at 9.5 would split
    neither night.
    """
    bjd = np.array([11.0, 10.0, 10.001, np.nan, 11.001])
    y = np.array([5.0, 1.0, 3.0, 100.0, 9.0])
    keys = np.array([8, 7, 7, 7, 8])
    starts = {7: 9.5}
    _, by, _, bkeys = bin_points(bjd, bjd, y, None, keys, np.inf, starts)
    low, high, scatter = bin_spread(bjd, bjd, y, keys, np.inf, starts)
    np.testing.assert_array_equal(bkeys, [7, 8])
    np.testing.assert_allclose(by, [2, 7])
    np.testing.assert_allclose(low, [10.0, 11.0])
    np.testing.assert_allclose(high, [10.001, 11.001])
    np.testing.assert_allclose(scatter, [np.sqrt(2), np.sqrt(8)])


def test_bin_spread_without_binning_is_one_image_per_point():
    """
    With a bin width of zero `bin_points` gives the points back as they
    are, so each "bin" is one image: it starts and ends at that image and
    has no scatter.
    """
    bjd = np.array([1.0, 2.0])
    x, y, keys = np.array([5.0, 6.0]), np.array([3.0, 4.0]), np.zeros(2, dtype=int)
    low, high, scatter = bin_spread(bjd, x, y, keys, 0)
    np.testing.assert_array_equal(low, x)
    np.testing.assert_array_equal(high, x)
    assert np.isnan(scatter).all()


def band_box(viewer):
    """The left, right, bottom and top of the shading of the scatter on the plot."""
    band = viewer.scatter_band
    return np.min(band.x), np.max(band.x), np.min(band.y), np.max(band.y)


def test_clicking_a_binned_point_shades_the_scatter_of_its_images():
    """
    Nothing is shaded until a binned point is clicked. Then a faint band in
    the colour of the star is drawn behind every point: across, from the
    first to the last of the images the point is the average of; up and
    down, one sample standard deviation of those images either side of the
    point. The axes stay as they were.
    """
    viewer = night_viewer(make_measurement_table())
    assert viewer.scatter_band is None
    axes = (viewer.x_scale.min, viewer.x_scale.max, viewer.y_scale.min, viewer.y_scale.max)
    images, point = scatters(viewer)[0], night_point(viewer)
    click_night(viewer)
    band = viewer.scatter_band
    assert viewer.figure.marks[0] is band
    scatter = np.std(images.y, ddof=1)
    assert scatter == pytest.approx(np.std([12.0, 12.1, 12.5, 13.0], ddof=1))
    assert band_box(viewer) == pytest.approx(
        (images.x.min(), images.x.max(), point.y[0] - scatter, point.y[0] + scatter)
    )
    assert band.fill_colors == point.colors
    assert band.fill_opacities == [SCATTER_BAND_OPACITY]
    assert 0 < SCATTER_BAND_OPACITY <= 0.25
    # Only the fill is seen, with no line round it, and it is not in the
    # legend. The line is hidden by its width: in the browser the fill is
    # part of the line, so a line made fully transparent takes the fill
    # with it.
    assert band.stroke_width == 0
    assert 0 not in band.opacities
    assert not band.display_legend
    assert axes == (
        viewer.x_scale.min, viewer.x_scale.max, viewer.y_scale.min, viewer.y_scale.max
    )


def test_shading_goes_when_a_single_image_is_clicked_or_the_plot_changes():
    """
    The band belongs to the binned point that is selected. Clicking a
    single image takes it off the plot, clicking the binned point again
    puts one back, and so does not pile bands up; drawing the plot again
    (here, for another quantity) takes it off too. A band that is taken off
    is closed, so it does not stay registered with ipywidgets.
    """
    from ipywidgets import Widget

    viewer = night_viewer(make_measurement_table())
    count = len(viewer.figure.marks)
    registered = set(Widget._active_widgets)
    click_night(viewer)
    first = viewer.scatter_band
    assert len(viewer.figure.marks) == count + 1
    images = scatters(viewer)[0]
    click(viewer, images.x[0], images.y[0])
    assert viewer.scatter_band is None
    assert first not in viewer.figure.marks
    assert len(viewer.figure.marks) == count
    assert first.comm is None
    assert set(Widget._active_widgets) == registered

    click_night(viewer)
    click_night(viewer)
    second = viewer.scatter_band
    assert len(viewer.figure.marks) == count + 1
    viewer.quantity.value = "Relative flux"
    assert viewer.scatter_band is None
    assert len(viewer.figure.marks) == count
    assert second.comm is None


def test_shading_is_of_the_bin_that_was_clicked():
    """
    With bins shorter than the night, the band covers the images of the
    bin clicked and no others: here the second 30 minute bin, which holds
    images 3 and 4 (43 and 58 minutes after the first).
    """
    viewer, table, rows = one_star_viewer()
    viewer.bin_minutes.value = 30
    images, bins = scatters(viewer)
    click(viewer, bins.x[1], bins.y[1])
    scatter = np.std(images.y[3:5], ddof=1)
    assert scatter == pytest.approx(np.std(np.asarray(table["mag_inst"][rows])[3:5], ddof=1))
    assert band_box(viewer) == pytest.approx(
        (images.x[3], images.x[4], bins.y[1] - scatter, bins.y[1] + scatter)
    )


def test_bin_of_one_image_has_no_shading():
    """
    One image has no scatter, so a bin holding a single image is not
    shaded: with 10 minute bins every image, 14.4 minutes apart, is alone,
    and selecting one adds nothing to the plot. (It is selected directly: a
    click there picks the single image, which is at the same place.)
    """
    viewer, _, _ = one_star_viewer()
    viewer.bin_minutes.value = 10
    images, bins = scatters(viewer)
    assert len(bins.x) == len(images.x)
    before = list(viewer.figure.marks)
    viewer._select([series for series in viewer._series if series[0] is bins][0], 2)
    assert bins.selected == [2]
    assert viewer.scatter_band is None
    assert list(viewer.figure.marks) == before


def test_shading_leaves_out_excluded_images():
    """
    An image left out of the average is left out of the band as well: with
    the fourth image excluded the band ends at the third, and its height is
    the scatter of the first three magnitudes about their mean.
    """
    viewer = night_viewer(make_measurement_table())
    exclude_image(viewer, 3)
    images, point = scatters(viewer)[0], night_point(viewer)
    assert len(images.x) == 3
    click_night(viewer)
    scatter = np.std([12.0, 12.1, 12.5], ddof=1)
    assert band_box(viewer) == pytest.approx(
        (images.x[0], images.x[2], point.y[0] - scatter, point.y[0] + scatter)
    )


def test_shading_with_several_nights_on_the_plot():
    """
    With every night on the plot the bins of each night are a mark of their
    own, and the band is still of the bin clicked: the second bin of the
    second night holds images 3 and 4 of that night, 0.1 magnitude apart.
    """
    viewer = LightCurveViewer(make_two_night_table())
    viewer.stars.value = (1,)
    viewer.bin_minutes.value = 30
    images = faded(viewer)[0]
    second_night = binned(viewer)[1]
    click(viewer, second_night.x[1], second_night.y[1])
    scatter = 0.1 / np.sqrt(2)
    assert band_box(viewer) == pytest.approx(
        (
            images.x[N_POINTS + 3],
            images.x[N_POINTS + 4],
            second_night.y[1] - scatter,
            second_night.y[1] + scatter,
        )
    )
    assert viewer.scatter_band.fill_colors == second_night.colors


# Where the brightness of star 1 of `make_peak_table` peaks.
PEAK_BJD = 2460001.6263


def make_peak_table():
    """
    Two stars in V, 25 images three minutes apart. The instrumental magnitude
    of star 1 is a parabola, brightest (12.0) at `PEAK_BJD` and 0.25 fainter
    36 minutes either side, with scatter of 0.02; star 2 is flat.
    """
    rng = np.random.default_rng(11)
    bjd = 2460001.6 + np.arange(25) / 480
    table = QTable()
    table["star_id"] = np.repeat([1, 2], 25)
    table["passband"] = "V"
    table["bjd"] = np.tile(bjd, 2)
    table["airmass"] = np.tile(1.1 + np.arange(25) / 100, 2)
    peak = 12.0 + 400 * (bjd - PEAK_BJD) ** 2
    table["mag_inst"] = np.concatenate([peak, np.full(25, 13.0)]) + rng.normal(0, 0.02, 50)
    table["mag_error"] = 0.02
    return table


def peak_viewer(stars=(1,)):
    """A viewer of `make_peak_table` with **Fit max/min** on."""
    viewer = LightCurveViewer(make_peak_table())
    viewer.stars.value = stars
    viewer.fit_toggle.value = True
    return viewer


def drag(viewer, start, end, y=None, buttons=1, ends="click"):
    """
    Send the viewer the messages the browser sends when the mouse is
    dragged from x = ``start`` to x = ``end`` on a plot 500 pixels wide: a
    move to the start, the button going down (which button is ``buttons``),
    a move to the end, and the click, or ``ends``, that the drag ends with
    (None to leave the button down).
    """
    xs = viewer.x_scale
    y = viewer.y_scale.min if y is None else y
    for event, x in (("mousemove", start), ("mousedown", start), ("mousemove", end), (ends, end)):
        if event is None:
            break
        if event == "mousedown":
            viewer._press._handle_custom_msg({"type": event, "buttons": buttons}, [])
            continue
        pixel = {"x": (x - xs.min) / (xs.max - xs.min) * 500, "y": 150}
        content = {"event": event, "pixel": pixel, "domain": {"x": x, "y": y}}
        viewer.figure.interaction._handle_custom_msg(content, [])


def fit_text(viewer):
    """What the viewer says about the fit, without the HTML around it."""
    return re.sub("<[^>]*>", "", viewer.fit_readout.value)


@pytest.mark.parametrize("degree, maximum", [(2, False), (3, True), (4, True)])
def test_fit_extremum_known_answer(degree, maximum):
    """
    Known answer: 30 points with scatter of 0.01 on a polynomial of each
    degree with no slope at t0. The fitted time is within three of its own
    errors of t0, and good to a minute; the fitted value is the one at t0;
    and the curve returned spans the times and turns at the fitted time.
    The error is scaled by how well the curve fits, so it is the same when
    every point is said to be ten times worse than it is.
    """
    rng = np.random.default_rng(5)
    t0 = 2460000.512
    times = np.linspace(2460000.48, 2460000.56, 30)
    d = (times - t0) / 0.04
    sign = -1 if maximum else 1
    shape = d**2 + (0.4 * d**3 if degree > 2 else 0) + (0.3 * d**4 if degree > 3 else 0)
    values = 5.0 + sign * 0.5 * shape + rng.normal(0, 0.01, 30)
    time, error, value, curve_times, curve_values = fit_extremum(
        times, values, np.full(30, 0.01), degree, maximum
    )
    assert 0 < error < 1 / 1440
    assert abs(time - t0) < 3 * error
    assert fit_extremum(times, values, np.full(30, 0.1), degree, maximum)[1] == pytest.approx(error)
    assert value == pytest.approx(5.0, abs=0.01)
    assert (curve_times[0], curve_times[-1]) == (times[0], times[-1])
    turn = curve_times[np.argmax(sign * -curve_values)]
    assert turn == pytest.approx(time, abs=2 * (curve_times[1] - curve_times[0]))


def test_fit_extremum_weights_by_the_errors():
    """
    Known answer: one point is far off an exact parabola that turns at
    0.04. When every point counts the same (no errors given) the time is
    where an ordinary least-squares parabola turns, more than a minute
    off; when the error of that point says it is a hundred times worse
    than the others, the time is within a few seconds of 0.04.
    """
    days = np.linspace(0.0, 0.1, 21)
    values = 3.0 + 200 * (days - 0.04) ** 2
    values[18] += 0.5
    errors = np.full(21, 0.01)
    errors[18] = 1.0
    c, b, _ = np.polyfit(days, values, 2)
    unweighted = fit_extremum(days + 2460000, values, None, 2, False)[0] - 2460000
    assert unweighted == pytest.approx(-b / (2 * c), abs=1e-6)
    assert abs(unweighted - 0.04) > 1 / 1440
    weighted = fit_extremum(days + 2460000, values, errors, 2, False)[0] - 2460000
    assert abs(weighted - 0.04) < 0.0001


def test_fit_extremum_gives_nothing_for_a_bad_range():
    """
    There is no answer when the values only rise across the range, when a
    minimum is asked of values that have only a maximum, or when there
    are too few points for the degree.
    """
    times = np.linspace(0.0, 0.1, 21) + 2460000
    peak = 3.0 - 200 * (times - 2460000.04) ** 2 + np.random.default_rng(2).normal(0, 0.01, 21)
    errors = np.full(21, 0.01)
    assert fit_extremum(times[:6], peak[:6], errors[:6], 2, True) is None
    assert fit_extremum(times, peak, errors, 2, False) is None
    assert fit_extremum(times[:3], peak[:3], errors[:3], 2, True) is None
    assert fit_extremum(times, peak, errors, 2, True) is not None


def test_fit_toggle_takes_the_mouse_from_pan_zoom_and_says_what_to_do():
    """
    Turning **Fit max/min** on turns pan/zoom off, since a drag cannot do
    both, and says to drag; turning it off says nothing. The choices are a
    maximum or a minimum and a degree of 2, 3 or 4. A table with no times
    has no fit controls.
    """
    viewer = LightCurveViewer(make_peak_table())
    assert list(viewer.fit_row.children)[:3] == [viewer.fit_toggle, viewer.fit_kind, viewer.fit_degree]
    viewer.pan_zoom.value = True
    viewer.fit_toggle.value = True
    assert viewer.pan_zoom.value is False
    assert "Drag across the plot" in fit_text(viewer)
    assert viewer.fit_readout.layout.visibility == "visible"
    viewer.fit_toggle.value = False
    assert viewer.fit_readout.layout.visibility == "hidden"
    assert LightCurveViewer(make_table(drop=["bjd"])).fit_row.layout.display == "none"


def test_dragging_a_range_fits_and_draws_the_time():
    """
    Known answer: a drag across the peak of star 1 gives its time, within
    three of the reported errors, in ``fit_result`` and under the plot. The
    range is shaded top to bottom, the curve is drawn across it, a dashed
    line marks the fitted time, and the brightest image is ringed, with
    how far it is from the fitted time said in minutes.
    """
    viewer = peak_viewer()
    x = scatters(viewer)[0].x
    drag(viewer, x[20] + 0.001, x[4] - 0.001)
    result = viewer.fit_result
    assert abs(result["bjd"] - PEAK_BJD) < 3 * result["bjd_error"] < 3 / 1440
    assert result["value"] == pytest.approx(12.0, abs=0.02)
    assert (result["star_id"], result["passband"], result["kind"], result["degree"]) == (
        1, "V", "Maximum", 2
    )
    assert night_label(result["night"]) == "2023-02-25"
    assert list(result["rows"]) == list(range(4, 21))
    assert viewer.fit_range == pytest.approx((x[4] - 0.001 + BJD_OFFSET, x[20] + 0.001 + BJD_OFFSET))
    assert (result["start"], result["end"]) == viewer.fit_range

    band, curve, line = lines(viewer)[0], *lines(viewer)[-2:]
    assert viewer.figure.marks[0] is band
    assert list(band.x) == pytest.approx([x[4] - 0.001, x[20] + 0.001, x[20] + 0.001, x[4] - 0.001])
    assert (curve.x[0], curve.x[-1]) == pytest.approx((x[4], x[20]))
    assert curve.y.min() == pytest.approx(result["value"], abs=1e-4)
    assert line.line_style == "dashed"
    assert list(line.x) == pytest.approx([result["bjd"] - BJD_OFFSET] * 2)
    ring = viewer.figure.marks[-1]
    y = scatters(viewer)[0].y
    brightest = 4 + np.argmin(y[4:21])
    assert (ring.x[0], ring.y[0], ring.fill) == (x[brightest], y[brightest], False)
    minutes = abs(x[brightest] + BJD_OFFSET - result["bjd"]) * 1440
    side = "before" if x[brightest] + BJD_OFFSET < result["bjd"] else "after"
    text = fit_text(viewer)
    assert f"BJD {result['bjd']:.5f} ± {result['bjd_error']:.5f}" in text
    assert "17 images" in text
    assert f"brightest image, ringed, is {minutes:.1f} minutes {side} that" in text

    # None of this moves the axes when the view is reset.
    y_range = (viewer.y_scale.min, viewer.y_scale.max)
    viewer.reset_view.click()
    assert (viewer.y_scale.min, viewer.y_scale.max) == y_range


def test_which_drags_mark_a_range():
    """
    A press and release a few pixels apart is a click on the point there
    and marks no range; nor does a drag with another mouse button, or
    while pan/zoom is on. A drag that ends on a point marks a range and does
    not pick the point. One that leaves the plot is fitted as far as it
    went. If the fit is switched off with the button still down, the drag
    is over: the next move of the mouse marks nothing.
    """
    viewer = peak_viewer()
    mark = scatters(viewer)[0]
    pixel = (viewer.x_scale.max - viewer.x_scale.min) / 500
    drag(viewer, mark.x[3], mark.x[3] + 2 * pixel, y=mark.y[3])
    assert mark.selected == [3]
    drag(viewer, mark.x[4], mark.x[20], buttons=2)
    viewer.pan_zoom.value = True
    drag(viewer, mark.x[4], mark.x[20])
    assert viewer.fit_range is None
    viewer.pan_zoom.value = False
    drag(viewer, mark.x[4] - 0.001, mark.x[20], y=mark.y[20])
    assert mark.selected == [3]
    assert list(viewer.fit_result["rows"]) == list(range(4, 21))
    drag(viewer, mark.x[2] - 0.001, mark.x[22] + 0.001, ends="mouseleave")
    assert list(viewer.fit_result["rows"]) == list(range(2, 23))
    drag(viewer, mark.x[4], mark.x[20], ends=None)
    viewer.fit_toggle.value = False
    move_mouse(viewer, mark.x[10], mark.y[10])
    assert viewer.fit_range is None and len(viewer.figure.marks) == 2


def test_a_range_over_two_nights_is_not_fitted():
    """
    With the same peak on two nights a day apart and every night plotted,
    a drag from the first night into the second gives no time (the curve
    would turn in the daytime between them) and says to keep to one night.
    """
    second = make_peak_table()
    second["bjd"] += 1
    viewer = LightCurveViewer(vstack([make_peak_table(), second]))
    viewer.stars.value = (1,)
    viewer.fit_toggle.value = True
    x = np.concatenate([mark.x for mark in scatters(viewer)])
    drag(viewer, x.min() + 0.02, x.max() - 0.02)
    assert viewer.fit_result is None
    assert "more than one night" in fit_text(viewer)


def test_fit_leaves_out_excluded_images_and_is_redone_when_the_plot_is():
    """
    Known answer: with an image in the range excluded, the fitted time is
    the one `fit_extremum` gives for the other images, the excluded image
    is named in ``fit_result``, and the fit is still drawn.
    """
    viewer = peak_viewer()
    table = viewer.table
    x = scatters(viewer)[0].x
    drag(viewer, x[4] - 0.001, x[20] + 0.001)
    before = viewer.fit_result["bjd"]
    click(viewer, x[10], scatters(viewer)[0].y[10])
    viewer.exclude_point.click()
    used = [row for row in range(4, 21) if row != 10]
    expected = fit_extremum(
        table["bjd"][used], table["mag_inst"][used], table["mag_error"][used], 2, False
    )
    result = viewer.fit_result
    assert result["bjd"] == pytest.approx(expected[0], abs=1e-7) and result["bjd"] != before
    assert result["bjd_error"] == pytest.approx(expected[1], rel=1e-3)
    assert (list(result["rows"]), list(result["excluded_rows"])) == (used, [10])
    assert viewer.figure.marks[-1].fill is False and viewer.figure.marks[-1].comm is not None


def test_fit_is_in_bjd_on_the_hours_axis_and_off_for_airmass():
    """
    The same range dragged on the axis of hours gives the same time, in
    BJD, as on the BJD axis, with the line drawn at that many hours. With
    airmass on the x axis the fit is switched off and cannot be turned on.
    """
    viewer = peak_viewer()
    x = scatters(viewer)[0].x
    drag(viewer, x[4] - 0.001, x[20] + 0.001)
    on_bjd_axis = viewer.fit_result["bjd"]
    viewer.fit_toggle.value = False
    assert viewer.fit_result is None and viewer.fit_range is None
    assert len(viewer.figure.marks) == 2
    viewer.x_axis.value = "Hours since first image"
    viewer.fit_toggle.value = True
    hours = scatters(viewer)[0].x
    drag(viewer, hours[4] - 0.024, hours[20] + 0.024)
    assert viewer.fit_result["bjd"] == pytest.approx(on_bjd_axis, abs=1e-7)
    assert list(lines(viewer)[-1].x) == pytest.approx([(on_bjd_axis - 2460001.6) * 24] * 2)
    viewer.x_axis.value = "Airmass"
    assert viewer.fit_toggle.value is False and viewer.fit_toggle.disabled
    assert viewer.fit_result is None and len(viewer.figure.marks) == 2
    viewer.x_axis.value = "BJD"
    assert not viewer.fit_toggle.disabled


def test_fit_is_of_the_single_images_of_the_star_clicked():
    """
    With two stars plotted nothing is fitted until a point of one is
    clicked; then that star is. Binning does not change the answer, since
    the fit is of the single images, not the bins.
    """
    viewer = peak_viewer(stars=(1, 2))
    star_1 = scatters(viewer)[0]
    drag(viewer, star_1.x[4] - 0.001, star_1.x[20] + 0.001)
    assert viewer.fit_result is None
    assert "Click a point of the star" in fit_text(viewer)
    click(viewer, star_1.x[12], star_1.y[12])
    unbinned = viewer.fit_result
    assert unbinned["star_id"] == 1
    assert abs(unbinned["bjd"] - PEAK_BJD) < 3 * unbinned["bjd_error"]
    assert fit_text(viewer).startswith("Maximum of star 1 at BJD")
    viewer.bin_minutes.value = 15
    assert viewer.fit_result["bjd"] == unbinned["bjd"]
    assert list(viewer.fit_result["rows"]) == list(range(4, 21))


def test_a_range_with_no_turning_point_says_to_pick_another():
    """
    A range on one side of the peak, or a minimum asked of a peak, gives no
    time: the readout says to pick a different range, the band stays and
    nothing else is drawn. Changing the degree fits again.
    """
    viewer = peak_viewer()
    x = scatters(viewer)[0].x
    drag(viewer, x[0] - 0.001, x[6] + 0.001)
    assert viewer.fit_result is None
    assert "pick a different range" in fit_text(viewer)
    assert len(lines(viewer)) == 2 and len(scatters(viewer)) == 1
    drag(viewer, x[4] - 0.001, x[20] + 0.001)
    assert viewer.fit_result["degree"] == 2
    viewer.fit_degree.value = 3
    assert viewer.fit_result["degree"] == 3
    assert abs(viewer.fit_result["bjd"] - PEAK_BJD) < 3 * viewer.fit_result["bjd_error"]
    viewer.fit_kind.value = "Minimum"
    assert viewer.fit_result is None
    assert "No minimum found" in fit_text(viewer)


# The file the times fitted on the night of `make_peak_table` are saved in,
# when the photometry file is photometry.ecsv.
TIMES_FILE = "photometry-2023-02-25-fitted-times.ecsv"


def fitted_viewer(photometry):
    """
    A viewer of the photometry file at ``photometry`` (read as a plain
    table), or of a table, with the peak of star 1 of `make_peak_table`
    fitted over images 4 to 20.
    """
    from unittest import mock

    with mock.patch("stellarphot.PhotometryData.read", QTable.read):
        viewer = LightCurveViewer(photometry)
    viewer.stars.value = (1,)
    viewer.fit_toggle.value = True
    x = scatters(viewer)[0].x
    drag(viewer, x[4] - 0.001, x[20] + 0.001)
    return viewer


def time_text(viewer):
    """What the viewer says about the last saved time, without the HTML around it."""
    return re.sub("<[^>]*>", "", viewer.time_status.value)


@pytest.fixture
def peak_file(tmp_path):
    """
    The path of a photometry file holding `make_peak_table`, with the names
    of the image files and the position of each star added.
    """
    table = make_peak_table()
    table["file"] = [f"image-{k % 25}.fits" for k in range(50)]
    table["ra"] = np.repeat([150.0, 151.0], 25) * u.deg
    table["dec"] = np.repeat([40.0, 41.0], 25) * u.deg
    path = tmp_path / "photometry.ecsv"
    table.write(path)
    return path


def test_save_time_writes_one_row_per_label(peak_file):
    """
    **Save time** is off until there is a fit. Saving writes the fit, as it
    is in ``fit_result``, to a file of the night beside the photometry file,
    with units, a note that the time is in TDB, the excluded image in the
    range named, and who saved it. Changing the curve hides the note, since
    the fit it was about is gone. Saving again with the same label replaces
    the row; another label adds one.
    """
    viewer = LightCurveViewer(make_peak_table())
    assert viewer.save_time.disabled
    viewer = fitted_viewer(peak_file)
    x, y = scatters(viewer)[0].x, scatters(viewer)[0].y
    click(viewer, x[10], y[10])
    viewer.exclude_point.click()
    assert not viewer.save_time.disabled
    viewer.time_label.value = "primary"
    viewer.save_time.click()
    assert time_text(viewer) == f"Saved in {TIMES_FILE}"
    path = peak_file.with_name(TIMES_FILE)
    saved = Table.read(path, format="ascii.ecsv")
    result = viewer.fit_result
    assert len(saved) == 1
    row = saved[0]
    assert (row["star_id"], row["passband"], row["night"]) == (1, "V", "2023-02-25")
    assert (row["ra"], row["dec"]) == (150.0, 40.0)
    assert (row["kind"], row["label"], row["degree"]) == ("Maximum", "primary", 2)
    assert (row["bjd"], row["bjd_error"]) == (result["bjd"], result["bjd_error"])
    assert (row["quantity"], row["value"]) == (result["quantity"], result["value"])
    assert (row["start"], row["end"]) == (result["start"], result["end"])
    assert (row["n_images"], row["n_excluded"], row["excluded_files"]) == (16, 1, "image-10.fits")
    assert (row["photometry_file"], row["saved_by"]) == ("photometry.ecsv", user_name())
    assert saved["bjd"].unit == u.day and saved["bjd_error"].unit == u.day
    assert saved["start"].unit == u.day and saved["end"].unit == u.day
    assert saved["ra"].unit == u.deg and "TDB" in saved["bjd"].description
    assert saved["bjd"].description.startswith("Fitted time")

    viewer.fit_degree.value = 3
    assert viewer.time_status.layout.visibility == "hidden"
    viewer.save_time.click()
    assert time_text(viewer) == f"Saved in {TIMES_FILE}, in place of the earlier one"
    assert list(Table.read(path, format="ascii.ecsv")["degree"]) == [3]
    viewer.time_label.value = "secondary"
    viewer.save_time.click()
    assert list(Table.read(path, format="ascii.ecsv")["label"]) == ["primary", "secondary"]


def test_fitted_times_of_different_nights_stack(peak_file, tmp_path):
    """
    The times saved from two nights' photometry, one with a label and an
    excluded image and one with neither and no positions, stack into one
    table with `astropy.table.vstack` and no warning.
    """
    from astropy.table import vstack

    first = fitted_viewer(peak_file)
    first.time_label.value = "primary"
    click(first, scatters(first)[0].x[10], scatters(first)[0].y[10])
    first.exclude_point.click()
    first.save_time.click()
    other = make_peak_table()
    other["bjd"] = other["bjd"] + 3
    (tmp_path / "other").mkdir()
    other_path = tmp_path / "other" / "photometry.ecsv"
    other.write(other_path)
    fitted_viewer(other_path).save_time.click()
    tables = [
        Table.read(peak_file.with_name(TIMES_FILE), format="ascii.ecsv"),
        Table.read(other_path.with_name("photometry-2023-02-28-fitted-times.ecsv"), format="ascii.ecsv"),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stacked = vstack(tables)
    assert list(stacked["night"]) == ["2023-02-25", "2023-02-28"]
    assert list(stacked["label"].filled("")) == ["primary", ""]
    assert np.isnan(stacked["ra"][1])


def test_a_time_that_cannot_be_saved_is_not(peak_file):
    """
    A viewer given a table says so and writes nothing; a damaged file of
    fitted times is not written over, and the note says why; and a fit of a
    night that cannot be told cannot be saved.
    """
    viewer = fitted_viewer(make_peak_table())
    viewer.save_time.click()
    assert time_text(viewer) == "Not saved: the viewer was given a table, not a file"
    path = peak_file.with_name(TIMES_FILE)
    path.write_text("not a table at all <b>")
    viewer = fitted_viewer(peak_file)
    viewer.save_time.click()
    assert time_text(viewer).startswith(f"Not saved in {TIMES_FILE}: ")
    assert path.read_text() == "not a table at all <b>"
    no_night = make_peak_table()
    no_night["night"] = np.nan
    viewer = fitted_viewer(no_night)
    assert viewer.fit_result is not None and viewer.save_time.disabled


def test_labels_match_however_they_are_typed(peak_file):
    """
    Saving twice with no label leaves one row, said to be in place of the
    earlier one (an empty label is read back from the file as missing), and
    a label typed with spaces round it is the same label as without them.
    """
    viewer = fitted_viewer(peak_file)
    path = peak_file.with_name(TIMES_FILE)
    viewer.save_time.click()
    viewer.save_time.click()
    assert time_text(viewer) == f"Saved in {TIMES_FILE}, in place of the earlier one"
    viewer.time_label.value = "primary"
    viewer.save_time.click()
    viewer.time_label.value = " primary "
    viewer.save_time.click()
    assert time_text(viewer) == f"Saved in {TIMES_FILE}, in place of the earlier one"
    assert list(Table.read(path, format="ascii.ecsv")["label"].filled("")) == ["", "primary"]
