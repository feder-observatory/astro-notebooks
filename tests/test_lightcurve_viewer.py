import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time
from astropy.table import MaskedColumn, QTable, Table

from astro_notebooks.lightcurve_viewer import (
    ALL_NIGHTS,
    MARKERS,
    LightCurveViewer,
    available_quantities,
    bin_points,
    default_stars,
    night_keys,
    night_label,
    night_options,
    observatory_longitude,
    png_file_name,
    quantity_values,
    star_options,
    x_axis_values,
)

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
    np.testing.assert_allclose(values, table["bjd"])
    assert label == "BJD"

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
    np.testing.assert_allclose(x, [2459910.0, np.nan, 2459910.2])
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
        "BJD": bjd,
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
    assert scatter.x.min() == pytest.approx(2460004.4)
    # the x axis follows the night
    assert viewer.x_scale.min == pytest.approx(2460004.4 - 0.05 * 0.05)
    assert viewer.x_scale.max == pytest.approx(2460004.45 + 0.05 * 0.05)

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
    viewer = LightCurveViewer(table, source_list)
    assert viewer.figure.display_toolbar is False
    assert viewer.figure.interaction is None
    viewer.pan_zoom.value = True
    interaction = viewer.figure.interaction
    assert type(interaction).__name__ == "PanZoom"
    assert interaction.scales == {"x": [viewer.x_scale], "y": [viewer.y_scale]}
    viewer.pan_zoom.value = False
    assert viewer.figure.interaction is None
    assert list(viewer.view_buttons.children) == [
        viewer.pan_zoom,
        viewer.reset_view,
        viewer.save_png,
    ]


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


def test_bin_points_drops_empty_bins():
    # A gap of an hour in the night leaves empty 5-minute bins between.
    minutes = np.array([0, 2, 61, 63.0])
    bjd = 2460000.0 + minutes / (24 * 60)
    y = np.array([1.0, 3, 5, 7])
    bx, by, berr, bkeys = bin_points(
        bjd, minutes, y, np.full(4, 0.1), np.zeros(4, dtype=int), 5
    )
    np.testing.assert_allclose(bx, [1, 62])
    np.testing.assert_allclose(by, [2, 6])
    assert np.isfinite(berr).all()


def test_bin_points_zero_is_no_binning():
    bjd = np.array([1.0, 2.0])
    x, y, keys = bjd.copy(), np.array([3.0, 4.0]), np.zeros(2, dtype=int)
    out = bin_points(bjd, x, y, None, keys, 0)
    assert out[0] is x and out[1] is y and out[2] is None


def test_bin_points_never_mixes_nights_and_skips_nan_error():
    bjd = np.array([10.0, 10.001, 11.0, 11.001])
    y = np.array([1.0, 3.0, 5.0, 7.0])
    err = np.array([0.1, np.nan, 0.1, 0.1])
    keys = np.array([7, 7, 8, 8])
    # A bin a day and a half wide would span both nights if keys were ignored.
    bx, by, berr, bkeys = bin_points(bjd, bjd, y, err, keys, 36 * 60)
    np.testing.assert_allclose(by, [2, 6])
    np.testing.assert_array_equal(bkeys, [7, 8])
    # As in lightkurve, a point with no error adds nothing to the sum.
    np.testing.assert_allclose(berr, [0.1 / 2, np.sqrt(2) * 0.1 / 2])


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
