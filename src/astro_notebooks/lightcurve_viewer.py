import getpass
import html
import io
import os
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

import ipyevents
import ipywidgets as ipw
import lmfit
import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.visualization import SqrtStretch
from astropy.time import Time
from bqplot import Axis, Figure, LinearScale, Lines, PanZoom, Scatter
from bqplot.colorschemes import CATEGORY10
from bqplot_image_gl.interacts import MouseInteraction
from erfa import ErfaError, ErfaWarning
from PIL import Image, ImageDraw

# Marker names (in the source list) of the stars a student most likely
# wants to see first. VSX is deliberately not here: a field can have dozens
# of VSX stars, and starting with all of them plotted is a mess.
DEFAULT_MARKER_NAMES = ("TESS Targets",)

# Room beyond the data on each axis, as a fraction of the range of the data.
AXIS_PADDING = 0.05

# bqplot's own colour cycle, so each star gets a colour of its own.
COLORS = list(CATEGORY10)

# Opacity of the unbinned points, and their error bars, shown faded behind
# the bins. Not much lower: they need to be seen on a dark background too.
UNBINNED_OPACITY = 0.45

# Marker shapes, one per night, when more than one night is plotted at once.
MARKERS = ("circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "plus")

# Size of the plot when the window has room for it, and the narrowest it
# gets when the window does not.
PLOT_WIDTH = "650px"
PLOT_HEIGHT = "450px"
PLOT_MIN_WIDTH = "250px"

# Width the buttons under the plot need to fit side by side. The picture of
# a clicked star goes beside them only when there is room for this as well.
READOUTS_MIN_WIDTH = "310px"

# Least time, in milliseconds, between two cursor positions sent from the
# browser: each one is a round trip to the kernel. astrowidgets uses the same.
CURSOR_THROTTLE = 70

# How far, in pixels, a click can be from a point and still pick it.
CLICK_TOLERANCE = 10

# How the point last clicked on is marked.
SELECTED_STYLE = {"stroke": "black", "stroke-width": 2}

# How solid the band is that shows the scatter of the images of a binned
# point that has been clicked: faint, so the points show through it.
SCATTER_BAND_OPACITY = 0.15

# Colour of what the fit of a time of maximum or minimum draws: the band of
# the range, the curve, the line at the fitted time and the ring.
FIT_COLOR = "crimson"

# How a point left out of the averages is drawn: a grey cross, with no error
# bar, so that it stands apart from the points of every star.
EXCLUDED_COLOR = "gray"
EXCLUDED_MARKER = "cross"
# Bigger than the other points (24), since a thin grey cross is easy to miss.
EXCLUDED_SIZE = 48

# File name of the PNG when the plot has no title.
DEFAULT_PNG_NAME = "light-curve"

# Width and height, in image pixels, of the picture of the star shown when a
# point is clicked. Odd, so that the star's own pixel is the middle one.
# Room for the photometry aperture, and some sky around it, at usual seeing.
CUTOUT_SIZE = 61

# How many screen pixels each image pixel of the cutout is drawn as, so that
# single pixels can be told apart.
CUTOUT_ZOOM = 2

# Percentiles of the cutout's own pixels that are drawn black and white. The
# same as the star cutouts of the image selector use.
CUTOUT_PERCENTILES = (1, 99.5)

# Endings of the names of FITS files that astropy decompresses as it reads
# them (see `read_cutout`).
COMPRESSED_SUFFIXES = (".gz", ".bz2", ".zip")

# Colour of the circle drawn at the photometry aperture, and of the parts of
# the cutout that are off the edge of the image.
APERTURE_COLOR = (255, 80, 80)
OFF_IMAGE_COLOR = (40, 60, 100)

X_AXIS_CHOICES = ("BJD", "Hours since first image", "Airmass")

# Subtracted from the BJD before it is plotted, so that the numbers along the
# axis are short enough to tell apart. It is what TESS light curves subtract,
# so times here can be compared with those directly.
BJD_OFFSET = 2457000

# Said in the label of the UTC axis, so that nobody takes its times for the
# time on the clock at the telescope (see `utc_ticks`).
UTC_NOTE = "light-time corrected"

# The most ticks the BJD axis, and the UTC axis along the top of the plot,
# are given.
MAX_TICKS = 6

# The fewest decimal places the BJD ticks are written with, however far
# apart they are: 0.0001 of a day is about 9 seconds.
BJD_MIN_DECIMALS = 4

# The most ticks the BJD axis is given. Fewer than `MAX_TICKS` because its
# labels are long, and have to fit side by side when the plot is narrow.
BJD_MAX_TICKS = 4

SECONDS_PER_DAY = 86400

# Spacings, in seconds, that the ticks of the UTC axis can have. Those of less
# than a day each divide a day evenly, so ticks fall on round times of day.
# The rest are 1, 2 and 5 days and powers of ten times those, up to more days
# than astropy has dates for.
UTC_TICK_STEPS = (
    1, 2, 5, 10, 15, 30,
    60, 120, 300, 600, 900, 1800,
    3600, 7200, 10800, 21600, 43200,
) + tuple(
    multiple * 10**power * SECONDS_PER_DAY for power in range(9) for multiple in (1, 2, 5)
)

# Month names for the dates on the UTC axis, which have to be short to fit.
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Room around the plot, in pixels. The top needs more when the UTC axis is
# drawn there, to keep its labels clear of the title.
PLOT_MARGIN = dict(top=50, bottom=50, left=70, right=20)
PLOT_MARGIN_TOP_WITH_UTC = 110

# Value of the night dropdown that means every night in the file.
ALL_NIGHTS = "all"

# Images further apart than this, in days, are on different nights when the
# table has no night column to say so.
NIGHT_GAP = 0.5

# Longitude, in degrees east, that nights are told apart by when the table
# does not say where it was observed from. Greenwich: a night key is then
# the UTC date of the noon before the observation.
DEFAULT_LONGITUDE = 0.0

# label -> (value column or None, error column, is a magnitude)
# The differential magnitude has no column of its own; it is computed from
# the relative flux. Both are scaled star by star so that the median
# relative flux of each star is 1, and its median differential magnitude 0.
QUANTITIES = {
    "Instrumental magnitude": ("mag_inst", "mag_error", True),
    "Relative flux": ("relative_flux", "relative_flux_error", False),
    "Differential magnitude": (None, "relative_flux_error", True),
    "Calibrated magnitude": ("mag_cal", "mag_cal_error", True),
}

# What a saved measurement of a night averages: name in the saved table ->
# (value column, error column) of the photometry table. These are the values
# as they are in the file, never the ones scaled star by star for plotting:
# a scaled value says nothing once tables of different nights are combined.
MEASURED_QUANTITIES = {
    "mag_cal": ("mag_cal", "mag_cal_error"),
    "mag_inst": ("mag_inst", "mag_error"),
    "relative_flux": ("relative_flux", "relative_flux_error"),
}

# Added to the name of the photometry file, less its ending, to name the files
# written beside it: the saved measurements (which have the date of the night
# in their name as well), and the points left out of the averages.
MEASUREMENTS_SUFFIX = "-night-measurements.ecsv"
FITTED_TIMES_SUFFIX = "-fitted-times.ecsv"
EXCLUSIONS_SUFFIX = "-excluded-points.ecsv"

# Between the names of the excluded image files of a saved measurement, which
# are all in one column.
FILE_SEPARATOR = "; "

# Units of the columns of the table of saved measurements that have one.
# They are the same whatever the photometry file has in it, so that the
# tables of different nights can be stacked.
MEASUREMENT_UNITS = {"ra": u.deg, "dec": u.deg, "bjd": u.day} | {
    name + ending: u.mag
    for name in ("mag_cal", "mag_inst")
    for ending in ("", "_error", "_scatter")
}

# Said of the time in the file of saved measurements, since a reader of the
# file cannot otherwise tell which time scale it is in.
BJD_DESCRIPTION = (
    "Mean of the bjd column of the photometry file over the images used "
    "(stellarphot writes it as a Barycentric Julian Date in TDB)"
)

# The same for the file of fitted times.
TIME_UNITS = {"ra": u.deg, "dec": u.deg} | dict.fromkeys(["bjd", "bjd_error", "start", "end"], u.day)
TIME_DESCRIPTION = (
    "Fitted time of the maximum or minimum, on the time scale of the bjd column "
    "of the photometry file (stellarphot writes it as a Barycentric Julian Date in TDB)"
)

# Tooltip of the button that saves a measurement, when it can be clicked and
# when it cannot.
SAVE_TOOLTIP_ON = "Save the average of the night whose point you clicked"
SAVE_TOOLTIP_OFF = 'Tick "One point per night", then click the point of a night, to save it'

# Column that has to be present for each quantity to be shown.
_REQUIRED_COLUMN = {
    label: (value_col if value_col is not None else "relative_flux")
    for label, (value_col, _, _) in QUANTITIES.items()
}


def _as_float_array(column):
    """
    Turn a table column into a plain float array, with NaN for masked values.

    Parameters
    ----------
    column : `astropy.table.Column`, `astropy.units.Quantity`, `astropy.time.Time` or array-like
        The column to convert.

    Returns
    -------
    numpy.ndarray
        Float values; masked entries become NaN.
    """
    if hasattr(column, "jd"):
        column = column.jd
    column = getattr(column, "value", column)
    return np.ma.filled(np.ma.asarray(column).astype(float), np.nan)


def _star_medians(table, values):
    """
    The median of ``values`` for each star, repeated for the rows of the star.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table. All rows count as one star if there is no
        ``star_id`` column.
    values : numpy.ndarray
        One value per row of ``table``; NaN is ignored.

    Returns
    -------
    numpy.ndarray
        The median of the star for each row. Rows of a star with no finite,
        positive median get 1, so that dividing by the result leaves them
        unchanged.
    """
    medians = np.ones_like(values)
    if "star_id" in table.colnames:
        ids = np.asarray(table["star_id"]).astype(int)
    else:
        ids = np.zeros(len(values), dtype=int)
    for star in np.unique(ids):
        rows = ids == star
        with warnings.catch_warnings():
            # An all-NaN star is a warning here and a NaN below, not an error.
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(values[rows])
        if np.isfinite(median) and median > 0:
            medians[rows] = median
    return medians


def available_quantities(table):
    """
    Work out which quantities can be shown for a table.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table.

    Returns
    -------
    available : list of str
        Labels of the quantities whose value column is in the table, in
        the order of `QUANTITIES`.
    missing : dict
        Label -> name of the missing column, for the quantities left out.
    """
    available = []
    missing = {}
    for label, column in _REQUIRED_COLUMN.items():
        if column in table.colnames:
            available.append(label)
        else:
            missing[label] = column
    return available, missing


def quantity_values(table, quantity):
    """
    Get the values, and their errors, of one of the quantities.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table.
    quantity : str
        One of the keys of `QUANTITIES`.

    Returns
    -------
    values : numpy.ndarray
        The values to plot. The relative flux is divided by the median
        relative flux of each star, so each star has a median of 1; the
        differential magnitude is computed from that scaled flux, so each
        star has a median of 0.
    errors : numpy.ndarray or None
        One-sigma errors in the same units as ``values``, or None if the
        table has no error column for this quantity.
    """
    value_col, error_col, _ = QUANTITIES[quantity]
    if quantity in ("Relative flux", "Differential magnitude"):
        flux = _as_float_array(table["relative_flux"])
        medians = _star_medians(table, flux)
        flux = flux / medians
        if error_col in table.colnames:
            flux_error = _as_float_array(table[error_col]) / medians
        else:
            flux_error = None
        if quantity == "Relative flux":
            return flux, flux_error
        with np.errstate(divide="ignore", invalid="ignore"):
            values = -2.5 * np.log10(flux)
            if flux_error is not None:
                errors = 2.5 / np.log(10) * flux_error / flux
            else:
                errors = None
        return values, errors

    values = _as_float_array(table[value_col])
    errors = _as_float_array(table[error_col]) if error_col in table.colnames else None
    return values, errors


def x_axis_values(table, choice, reference_bjd=None):
    """
    Get the values to plot along the x axis.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table.
    choice : str
        One of `X_AXIS_CHOICES`.
    reference_bjd : float, optional
        BJD that counts as hour zero for "Hours since first image". The
        earliest BJD in ``table`` if not given.

    Returns
    -------
    values : numpy.ndarray
        The x values. For "BJD" they are the BJD less `BJD_OFFSET`.
    label : str
        Label for the axis.
    """
    if choice == "BJD":
        return _as_float_array(table["bjd"]) - BJD_OFFSET, f"BJD \u2212 {BJD_OFFSET}"
    if choice == "Hours since first image":
        bjd = _as_float_array(table["bjd"])
        if reference_bjd is None:
            reference_bjd = np.nanmin(bjd)
        return (bjd - reference_bjd) * 24, "Hours since first image"
    if choice == "Airmass":
        return _as_float_array(table["airmass"]), "Airmass"
    raise ValueError(f"Unknown x axis choice: {choice!r}")


def round_ticks(low, high, max_ticks=MAX_TICKS):
    """
    Choose ticks at round numbers for a range.

    Parameters
    ----------
    low, high : float
        The ends of the range.
    max_ticks : int, optional
        The most ticks to give back.

    Returns
    -------
    ticks : numpy.ndarray
        The ticks, in order: multiples of 1, 2 or 5 times a power of ten,
        as close together as ``max_ticks`` allows. Empty if the range is
        empty or not finite.
    decimals : int
        The number of decimal places it takes to write the ticks out.
    """
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        return np.array([]), 0
    exponent = int(np.floor(np.log10((high - low) / max_ticks)))
    # Counted in whole numbers of 10**exponent, so that the ticks come out
    # as round as a float can be.
    unit = 10.0 ** abs(exponent)
    if exponent < 0:
        scaled_low, scaled_high = low * unit, high * unit
    else:
        scaled_low, scaled_high = low / unit, high / unit
    # 10 always does it, unless rounding made the exponent one too small (a
    # range of 0.6 with six ticks, say); then 20 does.
    for multiple in (1, 2, 5, 10, 20):
        first = int(np.ceil(scaled_low / multiple))
        last = int(np.floor(scaled_high / multiple))
        if last - first + 1 <= max_ticks:
            break
    whole = np.arange(first, last + 1) * multiple
    ticks = whole / unit if exponent < 0 else whole * unit
    if multiple >= 10:
        exponent += 1
    return ticks, max(0, -exponent)


def utc_ticks(low, high, max_ticks=MAX_TICKS):
    """
    Choose ticks at round UTC times for a range of BJD.

    The BJD is taken to be in the TDB time scale, as stellarphot writes it,
    and only the time scale is converted: the ticks are at the UTC of the
    barycentric time. That differs from the time on the clock at the
    telescope by the light travel time to the barycenter of the solar
    system, which is at most a little over 8 minutes; the label of the axis
    says so, with `UTC_NOTE`.

    Parameters
    ----------
    low, high : float
        The ends of the range, as full BJD (not less `BJD_OFFSET`).
    max_ticks : int, optional
        The most ticks to give back.

    Returns
    -------
    bjd : numpy.ndarray
        BJD of each tick, in order. Empty if the range is empty or not
        finite, is too short to have a whole second of UTC in it, or reaches
        dates so far off (tens of thousands of years) that astropy has no
        calendar for them.
    labels : list of str
        The UTC of each tick. If the ticks are a day or more apart it is the
        date: the month and day, like "Dec 2", when every tick is in the
        same year, and otherwise in full, like "2026-12-02". If they are
        closer it is the time of day, with seconds only if the ticks are
        less than a minute apart; a tick at midnight is labelled with the
        month and day that start there, so that the date is on the axis
        where it changes.
    title : str
        Label for the axis. It says that the times are corrected for light
        travel time, and has in it what the tick labels leave out: the year
        when they are months and days, and the date the range starts on
        when they are times of day.
    """
    nothing = np.array([]), [], ""
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        return nothing
    with warnings.catch_warnings():
        # A date far from the present is a "dubious year" to ERFA, because
        # the leap seconds there are not known; the ticks are still fine.
        warnings.simplefilter("ignore", ErfaWarning)
        try:
            # Seconds of UTC since MJD 0, counting every day as 86400 of them.
            start, end = Time([low, high], format="jd", scale="tdb").utc.mjd * SECONDS_PER_DAY
            for step in UTC_TICK_STEPS:
                first = int(np.ceil(start / step))
                last = int(np.floor(end / step))
                if last - first + 1 <= max_ticks:
                    break
            day, second_of_day = np.divmod(np.arange(first, last + 1) * step, SECONDS_PER_DAY)
            # Each tick is so many seconds after midnight, not that fraction
            # of its day: a day with a leap second in it is 86401 s long.
            midnight = Time(day, format="mjd", scale="utc")
            bjd = (midnight + second_of_day * u.s).tdb.jd
            date = midnight.ymdhms
            first_date = Time(start // SECONDS_PER_DAY, format="mjd", scale="utc").ymdhms
        except ErfaError:
            # A date too far off for ERFA to work with, as when a file has a
            # BJD of zero in it.
            return nothing
    # Only on a day with a leap second can a tick be (a second) off the end.
    inside = (bjd >= low) & (bjd <= high)
    if not inside.any():
        return nothing
    bjd, second_of_day, date = bjd[inside], second_of_day[inside], date[inside]
    full_date = [f"{d['year']:04d}-{d['month']:02d}-{d['day']:02d}" for d in date]
    month_and_day = [f"{MONTHS[d['month'] - 1]} {d['day']}" for d in date]
    if step >= SECONDS_PER_DAY:
        years = set(date["year"])
        if len(years) == 1:
            return bjd, month_and_day, f"UTC date ({UTC_NOTE}), {years.pop()}"
        return bjd, full_date, f"UTC date ({UTC_NOTE})"
    hour, rest = np.divmod(second_of_day, 3600)
    minute, second = np.divmod(rest, 60)
    if step < 60:
        labels = [f"{h:02d}:{m:02d}:{s:02d}" for h, m, s in zip(hour, minute, second)]
    else:
        labels = [f"{h:02d}:{m:02d}" for h, m in zip(hour, minute)]
    labels = [
        date if at_midnight else label
        for label, date, at_midnight in zip(labels, month_and_day, second_of_day == 0)
    ]
    # Only the first date, to keep the label short enough for a narrow plot:
    # each later date is on the tick at the midnight it starts.
    first_date = f"{first_date['year']:04d}-{first_date['month']:02d}-{first_date['day']:02d}"
    on_or_from = "on" if start // SECONDS_PER_DAY == end // SECONDS_PER_DAY else "from"
    return bjd, labels, f"UTC ({UTC_NOTE}) {on_or_from} {first_date}"


def _tick_label_key(value):
    """
    The key bqplot looks the label of a tick on the UTC axis up by.

    bqplot keeps tick labels in a JavaScript object, and so looks each one
    up by the text JavaScript turns the tick's value into: the fewest digits
    that read back as the same number, with no exponent and no ".0" on a
    whole number. (JavaScript does use an exponent below 0.000001 and from
    1e21 up. No tick is in either range: ticks are on whole seconds of UTC,
    which TDB is a fraction of a second off, so the nearest one to zero, at
    BJD `BJD_OFFSET`, is 0.000002 from it.)
    """
    # Adding zero turns -0.0, which would be written "-0", into 0.0.
    return np.format_float_positional(float(value) + 0.0, trim="-")


class _TickValuesLastAxis(Axis):
    """
    A bqplot axis that sends its ``tick_values`` after its other changes.

    When bqplot's JavaScript gets new ``tick_values`` it draws the ticks
    again a moment later, on the next animation frame, but with the tick
    labels it has at the time it got them. If new ``tick_labels`` or a new
    ``tick_format`` come after the ``tick_values`` in the same message, that
    later drawing puts the old labels back over the new ones, and a tick with
    no old label is written as a bare number such as "4.375678e+3".
    ipywidgets puts the changes made in one ``hold_sync`` block into a
    message in the order of a Python set, which changes from one kernel to
    the next, so this happened in some kernels and not others.
    """

    def send_state(self, key=None):
        """
        Send the state of ``key`` to the browser, with ``tick_values`` last.

        Parameters
        ----------
        key : str, iterable of str or None, optional
            Names of the traits to send; None sends all of them.
        """
        if key is not None and not isinstance(key, str):
            key = sorted(key, key=lambda name: name == "tick_values")
        super().send_state(key)


def bin_points(bjd, x, y, err, keys, bin_minutes, night_starts=None):
    """
    Average the points of one star into bins of time.

    Parameters
    ----------
    bjd : numpy.ndarray
        Time of each point, in days. Points with no time are left out.
    x, y : numpy.ndarray
        The plotted values of each point.
    err : numpy.ndarray or None
        The error of each point in ``y``, or None if there are none.
    keys : numpy.ndarray
        The night of each point (see `night_keys`); a bin never mixes nights.
    bin_minutes : float
        Width of a bin in minutes. Zero or less means no binning, and the
        points are given back as they are. Infinity puts each whole night in
        one bin.
    night_starts : dict, optional
        The time, in days, the bins of each night start at, by night key.
        For a night not in it, the first time of the night in ``bjd``. The
        viewer gives the first image of each night including the points left
        out of the averages, so that leaving one out does not move the bins.

    Returns
    -------
    x, y, err, keys : numpy.ndarray
        One entry per bin that has a point in it, in order of time. ``x``
        and ``y`` are the means of the points in the bin. ``err`` (None if
        ``err`` was None) is the error of that mean, the errors of the points
        added in quadrature and divided by their number; it is NaN if any
        point in the bin has no error. Bins start at the first image of each
        night of the star, unless ``night_starts`` says otherwise.
    """
    if not bin_minutes or bin_minutes <= 0:
        return x, y, err, keys
    numbers, bin_keys = _bin_numbers(bjd, keys, bin_minutes, night_starts)
    out_x = np.empty(len(bin_keys))
    out_y = np.empty(len(bin_keys))
    out_err = np.empty(len(bin_keys)) if err is not None else None
    for n in range(len(bin_keys)):
        members = numbers == n
        out_x[n] = x[members].mean()
        out_y[n] = y[members].mean()
        if err is not None:
            out_err[n] = np.sqrt(np.sum(err[members] ** 2)) / members.sum()
    return out_x, out_y, out_err, bin_keys


def bin_spread(bjd, x, y, keys, bin_minutes, night_starts=None):
    """
    How far the points of each bin of `bin_points` are spread out.

    Parameters
    ----------
    bjd, x, y, keys, bin_minutes, night_starts
        As for `bin_points`.

    Returns
    -------
    x_low, x_high, scatter : numpy.ndarray
        One entry per bin, the same bins in the same order as `bin_points`
        gives. ``x_low`` and ``x_high`` are the smallest and largest ``x``
        of the points in the bin, and ``scatter`` the sample standard
        deviation of their ``y``, which is NaN for a bin of one point. With
        no binning each point is a bin of its own.
    """
    if not bin_minutes or bin_minutes <= 0:
        return x, x, np.full(len(x), np.nan)
    numbers, bin_keys = _bin_numbers(bjd, keys, bin_minutes, night_starts)
    x_low = np.empty(len(bin_keys))
    x_high = np.empty(len(bin_keys))
    scatter = np.full(len(bin_keys), np.nan)
    for n in range(len(bin_keys)):
        members = numbers == n
        x_low[n] = x[members].min()
        x_high[n] = x[members].max()
        if members.sum() > 1:
            scatter[n] = np.std(y[members], ddof=1)
    return x_low, x_high, scatter


def _bin_numbers(bjd, keys, bin_minutes, night_starts=None):
    """
    Which bin of time each point of one star is in.

    Parameters
    ----------
    bjd, keys, bin_minutes, night_starts
        As for `bin_points`; ``bin_minutes`` must be more than zero.

    Returns
    -------
    numbers : numpy.ndarray
        The bin of each point, counted from zero in order of time (nights
        by the time their bins start, then the bins of a night in turn);
        -1 for a point with no time, which is in no bin.
    bin_keys : numpy.ndarray
        The night of each bin.
    """
    good = np.isfinite(bjd)
    numbers = np.full(len(bjd), -1, dtype=np.int64)
    if not good.any():
        return numbers, keys[good]
    width = bin_minutes / (24 * 60)
    index = np.zeros(len(bjd), dtype=np.int64)
    night_start = {}
    for key in np.unique(keys[good]):
        in_night = good & (keys == key)
        night_start[key] = (night_starts or {}).get(key, bjd[in_night].min())
        index[in_night] = np.floor(
            (bjd[in_night] - night_start[key]) / width
        ).astype(np.int64)
    # Bins in time order: nights by their first image, then bin number.
    bins = sorted({(night_start[k], k, i) for k, i in zip(keys[good], index[good])})
    bin_keys = np.empty(len(bins), dtype=keys.dtype)
    for n, (_, key, i) in enumerate(bins):
        numbers[good & (keys == key) & (index == i)] = n
        bin_keys[n] = key
    return numbers, bin_keys


def _flat_topped_polynomial(t, t0, y0, a2, a3, a4):
    """A polynomial in ``t - t0`` with no linear term, so its slope at ``t0`` is zero."""
    d = t - t0
    return y0 + a2 * d**2 + a3 * d**3 + a4 * d**4


def fit_extremum(times, values, errors, degree, maximum):
    """
    Fit a polynomial to find when ``values`` are at a maximum or minimum.

    The curve is ``y0 + a2*(t - t0)**2 + a3*(t - t0)**3 + a4*(t - t0)**4``,
    as far as ``degree``. It has no linear term, so ``t0`` is where it
    turns, and the error of the fit on ``t0`` is the error of the time. The
    fit is done by lmfit, which scales that error by how well the curve fits.

    Parameters
    ----------
    times : array-like
        The time of each point, for example as BJD.
    values : array-like
        The value of each point.
    errors : array-like or None
        The error of each point; the points are weighted by one over it.
        None to have every point count the same.
    degree : int
        The degree of the polynomial: 2, 3 or 4.
    maximum : bool
        True to find a maximum of ``values``, False to find a minimum.

    Returns
    -------
    tuple or None
        The time of the maximum or minimum, its error, the value of the
        curve there, and the curve itself as two arrays (times across the
        range of ``times``, and its value at each). None when no time can be
        had: there are too few points, the curve turns the wrong way or
        outside the range, or lmfit cannot tell the error.
    """
    times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if times.size < degree + 2:
        return None
    # The fit is done in a time that runs from -1 to 1 across the range:
    # a step in BJD is too coarse for the fitter, and powers of a fraction
    # of a day are tiny numbers.
    middle, half = (times.max() + times.min()) / 2, np.ptp(times) / 2
    start = np.argmax(values) if maximum else np.argmin(values)
    model = lmfit.Model(_flat_topped_polynomial)
    params = model.make_params(
        t0=(times[start] - middle) / half,
        y0=values[start],
        a2=(-1 if maximum else 1) * np.ptp(values),
        a3=dict(value=0, vary=degree >= 3),
        a4=dict(value=0, vary=degree >= 4),
    )
    weights = None if errors is None else 1 / np.asarray(errors, dtype=float)
    best = model.fit(values, params, t=(times - middle) / half, weights=weights).params
    t0 = best["t0"]
    if t0.stderr is None or abs(t0.value) >= 1 or (best["a2"].value < 0) != maximum:
        return None
    curve = np.linspace(-1, 1, 100)
    return (
        middle + half * t0.value,
        half * t0.stderr,
        best["y0"].value,
        middle + half * curve,
        _flat_topped_polynomial(curve, **best.valuesdict()),
    )


def night_measurement(table, rows):
    """
    Average each measured quantity over some rows of a photometry table.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table.
    rows : numpy.ndarray
        The rows to average, as indices: the images of one star, in one
        passband, on one night, that are not left out.

    Returns
    -------
    dict
        For each ``name`` in `MEASURED_QUANTITIES`: ``name``, the mean of the
        rows that have a value; ``name_error``, the error of that mean, the
        errors of those rows added in quadrature and divided by their number
        (NaN if any of them has no error, or the table has no error column);
        ``name_scatter``, their standard deviation (NaN for fewer than two);
        and ``name_n``, how many there are. A quantity the table does not
        have, or that no row has a value of, is NaN with an ``n`` of 0.

    Notes
    -----
    The mean and its error are worked out as `bin_points` does, so the value
    saved for a night is the one plotted for it. The scatter is there because
    the error of the mean comes only from the errors of the single images,
    and those are often too small.
    """
    result = {}
    for name, (value_col, error_col) in MEASURED_QUANTITIES.items():
        mean = error = scatter = np.nan
        n = 0
        if value_col in table.colnames:
            values = _as_float_array(table[value_col])[rows]
            good = np.isfinite(values)
            values = values[good]
            n = int(values.size)
            if n:
                mean = float(values.mean())
                if error_col in table.colnames:
                    errors = _as_float_array(table[error_col])[rows][good]
                    error = float(np.sqrt(np.sum(errors**2)) / n)
            if n > 1:
                scatter = float(values.std(ddof=1))
        result[name] = mean
        result[f"{name}_error"] = error
        result[f"{name}_scatter"] = scatter
        result[f"{name}_n"] = n
    return result


def user_name():
    """
    The name of whoever is running the notebook.

    Returns
    -------
    str
        The JupyterHub user name if the notebook is on a hub, the login name
        otherwise, or ``""`` if neither can be found.
    """
    name = os.environ.get("JUPYTERHUB_USER")
    if name:
        return name
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return ""


def observatory_longitude(table):
    """
    The longitude the table was observed from, if it says.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table. A `stellarphot.PhotometryData` carries the
        observatory as a table attribute; a plain table read from a
        stellarphot file has it, serialised, in
        ``meta["__attributes__"]["observatory"]``.

    Returns
    -------
    float or None
        Longitude in degrees, east positive, between -180 and 180; None if
        the table does not say.
    """
    observatory = getattr(table, "observatory", None)
    if observatory is None:
        observatory = table.meta.get("__attributes__", {}).get("observatory")
    if isinstance(observatory, dict):
        longitude = observatory.get("longitude")
    else:
        longitude = getattr(observatory, "longitude", None)
    if longitude is None:
        return None
    try:
        longitude = float(u.Quantity(longitude, u.deg).to_value(u.deg))
    except (TypeError, ValueError, u.UnitConversionError):
        return None
    if not np.isfinite(longitude):
        return None
    return (longitude + 180) % 360 - 180


def night_keys(table, longitude=None):
    """
    Work out which night each row of a table belongs to.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table. The ``night`` column stellarphot writes, the MJD of
        local noon before the evening of the observation, is used if there is
        one. Otherwise images are grouped by gaps of more than `NIGHT_GAP`
        days in ``bjd``, and each group is keyed the way stellarphot does it:
        the MJD of the local noon before its first image.
    longitude : float, optional
        Longitude of the observatory in degrees east, used to find local
        noon when there is no ``night`` column. The longitude in the table,
        if there is one (see `observatory_longitude`), or
        `DEFAULT_LONGITUDE` if not given.

    Returns
    -------
    numpy.ndarray
        Integer key of the night of each row; -1 for a row whose night
        cannot be told. Different nights always have different keys.
    """
    if "night" in table.colnames:
        night = _as_float_array(table["night"])
        return np.where(np.isfinite(night), night, -1).astype(int)
    keys = np.full(len(table), -1, dtype=int)
    if "bjd" not in table.colnames:
        return keys
    bjd = _as_float_array(table["bjd"])
    finite = np.isfinite(bjd)
    if not finite.any():
        return keys
    if longitude is None:
        longitude = observatory_longitude(table)
    if longitude is None:
        longitude = DEFAULT_LONGITUDE
    order = np.argsort(bjd[finite], kind="stable")
    sorted_bjd = bjd[finite][order]
    starts = np.concatenate([[True], np.diff(sorted_bjd) > NIGHT_GAP])
    group = np.cumsum(starts) - 1
    # Local time is UTC plus a whole number of hours, as in stellarphot, so
    # that a file with a night column and one without label a night alike.
    hours_east = int(longitude / 15)
    local_mjd = sorted_bjd[starts] - 2400000.5 + hours_east / 24
    group_key = np.floor(local_mjd - 0.5).astype(int)
    # Two nights could only share a key if one had a lone image within a
    # few hours of noon; still, each night gets a key of its own.
    for i in range(1, group_key.size):
        group_key[i] = max(group_key[i], group_key[i - 1] + 1)
    sorted_keys = np.empty(sorted_bjd.size, dtype=int)
    sorted_keys[order] = group_key[group]
    keys[finite] = sorted_keys
    return keys


def night_label(key):
    """
    The date of a night, as text, from its key.

    The key is the MJD of local noon before the night, so the label is the
    date of the evening the night began.
    """
    return Time(int(key), format="mjd", scale="utc").to_value("iso", subfmt="date")


def png_file_name(title):
    """
    The name of the PNG file to save a plot as.

    Parameters
    ----------
    title : str
        Title of the plot.

    Returns
    -------
    str
        The title with characters that cannot be in a file name replaced,
        and ``.png`` on the end; or ``light-curve.png`` if the title is
        empty.
    """
    name = re.sub(r'[\\/:*?"<>|]+', "-", title)
    name = " ".join(name.split()).strip(" .-")
    return (name or DEFAULT_PNG_NAME) + ".png"


def night_options(keys):
    """
    The nights to offer in a dropdown.

    Parameters
    ----------
    keys : numpy.ndarray
        Output of `night_keys`.

    Returns
    -------
    list of tuple
        ``(label, key)`` for each night, earliest first. Rows with no night
        are left out.
    """
    return [(night_label(k), int(k)) for k in np.unique(keys) if k >= 0]


def _marker_names(source_list):
    """Map star_id -> marker name for a source list, empty if no list."""
    if source_list is None or "marker name" not in source_list.colnames:
        return {}
    return {
        int(star_id): str(name)
        for star_id, name in zip(source_list["star_id"], source_list["marker name"])
    }


def star_options(table, source_list=None):
    """
    List the stars in a table, labelled for a selection widget.

    Parameters
    ----------
    table : `astropy.table.Table`
        Photometry table (already limited to one passband if wanted).
    source_list : `astropy.table.Table`, optional
        Table with columns ``star_id`` and ``marker name``.

    Returns
    -------
    list of tuple
        ``(label, star_id)`` for each star in the table, sorted by id. The
        label is the id and the marker name, or only the id if there is no
        marker name for the star.
    """
    names = _marker_names(source_list)
    options = []
    star_ids = np.asarray(table["star_id"]).astype(int)
    for star_id in sorted({int(s) for s in star_ids}):
        if star_id in names:
            label = f"{star_id:3d} {names[star_id]}"
        else:
            label = f"{star_id:3d}"
        options.append((label, star_id))
    return options


def default_stars(options, source_list=None):
    """
    Pick the stars to show when nothing has been selected yet.

    Parameters
    ----------
    options : list of tuple
        Output of `star_options`.
    source_list : `astropy.table.Table`, optional
        Table with columns ``star_id`` and ``marker name``.

    Returns
    -------
    tuple
        Ids of the stars marked as one of `DEFAULT_MARKER_NAMES`, or the
        first star if there are none, or nothing if there are no stars.
    """
    names = _marker_names(source_list)
    chosen = tuple(
        star_id
        for _, star_id in options
        if names.get(star_id) in DEFAULT_MARKER_NAMES
    )
    if not chosen and options:
        chosen = (options[0][1],)
    return chosen


def _first_image_hdu(hdul):
    """
    The first HDU of a FITS file that holds a 2-D image.

    Parameters
    ----------
    hdul : `astropy.io.fits.HDUList`
        The opened file.

    Returns
    -------
    HDU or None
        The HDU, or None if no HDU holds a 2-D image.
    """
    for hdu in hdul:
        if hdu.is_image and hdu.header.get("NAXIS") == 2:
            return hdu
    return None


def read_cutout(path, x, y, size=CUTOUT_SIZE):
    """
    Read a square of an image around a star, and only that, from disk.

    Parameters
    ----------
    path : str or `os.PathLike`
        A FITS file. The first HDU that holds a 2-D image is used.
    x, y : float
        Pixel position of the star, counted from 0 at the middle of the
        first pixel, as photutils (and so stellarphot) counts it.
    size : int, optional
        Width and height of the square, in pixels.

    Returns
    -------
    cutout : numpy.ndarray or None
        ``size`` by ``size`` float32 pixels, with the star in the pixel at
        ``size // 2`` in each direction; NaN where the square is off the
        edge of the image. None if the star itself is off the image or the
        file has no 2-D image.
    x, y : float
        The position of the star in ``cutout``.

    Notes
    -----
    Only the rows and columns of the square, clipped at the edges of the
    image, are read, through ``hdu.section``: a whole 4096 x 4096 frame is
    never in memory. ``section`` also applies BZERO and BSCALE.

    A compressed file (one whose name ends in a suffix of
    `COMPRESSED_SUFFIXES`) is decompressed from its start up to the rows
    wanted. Read a row at a time, as ``section`` reads a square, it would be
    decompressed again for every row (some 8 s for a 4096 x 4096 image), so
    the whole width of the square's rows is read in one go (a few tenths of
    a second, and well under a megabyte) and the columns cut from that.
    """
    half = size // 2
    center_x, center_y = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    x0, y0 = center_x - half, center_y - half
    with fits.open(path) as hdul:
        hdu = _first_image_hdu(hdul)
        if hdu is None:
            return None, None, None
        n_y, n_x = hdu.shape
        if not (0 <= center_x < n_x and 0 <= center_y < n_y):
            return None, None, None
        read_x0, read_y0 = max(x0, 0), max(y0, 0)
        read_x1, read_y1 = min(x0 + size, n_x), min(y0 + size, n_y)
        cutout = np.full((size, size), np.nan, dtype=np.float32)
        if Path(path).suffix.lower() in COMPRESSED_SUFFIXES:
            pixels = hdu.section[read_y0:read_y1, :][:, read_x0:read_x1]
        else:
            pixels = hdu.section[read_y0:read_y1, read_x0:read_x1]
        cutout[read_y0 - y0 : read_y1 - y0, read_x0 - x0 : read_x1 - x0] = pixels
    return cutout, x - x0, y - y0


def cutout_png(cutout, x, y, radius=None, zoom=CUTOUT_ZOOM):
    """
    Turn a cutout into a PNG that shows its pixels, the right way up.

    Parameters
    ----------
    cutout : numpy.ndarray
        The pixels, NaN where there are none (off the edge of the image).
    x, y : float
        Position of the star in ``cutout``, counted from 0 at the middle of
        the first pixel.
    radius : float, optional
        Radius, in pixels, of the photometry aperture, drawn as a circle
        around the star. No circle if None or not finite.
    zoom : int, optional
        How many pixels of the PNG each pixel of ``cutout`` becomes.

    Returns
    -------
    bytes
        An 8-bit RGB PNG. The `CUTOUT_PERCENTILES` of the finite pixels are
        black and white (white is the brightest pixel if that percentile is
        no brighter than black), with a square root stretch between them so that
        the sky is not lost under a bright star. The first row is at the
        bottom, as the image viewers of this package draw it. Pixels off
        the image are `OFF_IMAGE_COLOR`. Each pixel is a square of ``zoom``
        by ``zoom``, not smoothed.
    """
    finite = np.isfinite(cutout)
    gray = np.zeros(cutout.shape)
    if finite.any():
        black, white = np.percentile(cutout[finite], CUTOUT_PERCENTILES)
        if white <= black:
            # A star of only a pixel or two on flat sky.
            white = cutout[finite].max()
        if white > black:
            gray = SqrtStretch()(np.clip((cutout - black) / (white - black), 0, 1))
    rgb = np.repeat(np.nan_to_num(gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    rgb[~finite] = OFF_IMAGE_COLOR
    rows = cutout.shape[0]
    image = Image.fromarray(np.flipud(rgb), mode="RGB")
    image = image.resize((image.width * zoom, image.height * zoom), Image.NEAREST)
    if radius is not None and np.isfinite(radius) and radius > 0:
        # The middle of pixel i is at (i + 0.5) * zoom in the PNG; rows count
        # up from the bottom.
        center_x = (x + 0.5) * zoom
        center_y = (rows - 0.5 - y) * zoom
        r = radius * zoom
        ImageDraw.Draw(image).ellipse(
            [center_x - r, center_y - r, center_x + r, center_y + r], outline=APERTURE_COLOR
        )
    buffer = io.BytesIO()
    image.save(buffer, format="png")
    return buffer.getvalue()


def _pixel_value(column, row):
    """
    One value of a column given in pixels, as a plain float.

    Parameters
    ----------
    column : `astropy.table.Column` or `astropy.units.Quantity`
        A column such as ``xcenter`` or ``aperture``.
    row : int
        The row.

    Returns
    -------
    float or None
        The value, or None if it is masked, not finite, or has a unit
        other than pixels.
    """
    unit = getattr(column, "unit", None)
    if unit is not None and unit != u.pix:
        return None
    value = _as_float_array(column[row : row + 1])[0]
    return float(value) if np.isfinite(value) else None


class LightCurveViewer(ipw.HBox):
    """
    Interactive light curves: the plot on the left, the controls on the right.

    Parameters
    ----------
    photometry : str, `pathlib.Path` or `astropy.table.Table`
        The photometry file written by stellarphot (read with
        `stellarphot.PhotometryData.read`), or a table already loaded.
    source_list : str, `pathlib.Path` or `astropy.table.Table`, optional
        The source list file, with columns ``star_id`` and ``marker name``,
        or a table already loaded. Used to label the stars.
    **kwargs
        Passed on to `ipywidgets.HBox`.

    Attributes
    ----------
    figure : `bqplot.Figure`
        The plot. It is never replaced, only its ``marks`` are.
    utc_axis : `bqplot.Axis`
        The axis along the top of the plot that gives the UTC date and time
        of the BJD along the bottom (see `utc_ticks`). Only drawn when the
        x axis is BJD.
    night : `ipywidgets.Dropdown`
        The night to plot, or `ALL_NIGHTS`. Only shown in the controls when
        the file has more than one night.
    bin_minutes : `ipywidgets.BoundedFloatText`
        Width, in minutes, of the bins of time the points are averaged in;
        0 for no binning. Not shown when the table has no ``bjd`` column.
    whole_night : `ipywidgets.Checkbox`
        Averages each night into one point, whatever ``bin_minutes`` says.
        Not shown when the table has no ``bjd`` column.
    cursor_readout : `ipywidgets.HTML`
        The x and y of the mouse cursor over the plot, in the units of the
        axes, just under the plot; hidden when the cursor leaves the plot.
    point_readout : `ipywidgets.HTML`
        The value and error of the last point clicked, its x, and the image
        file it is from if the point is a single image, under the cursor
        readout; hidden when the plot is redrawn.
    cutout : `ipywidgets.Image`
        A picture of the star, from the image file of the last point clicked,
        with its photometry aperture, beside the readouts and buttons, or
        under them when the plot is narrow (see `read_cutout` and
        `cutout_png`). Shown only for a point that is a single image,
        whose file is in the same folder as the photometry file; hidden, but
        keeping its place, otherwise. Left out of the layout altogether when
        there can never be one: when the viewer was given a table rather
        than a file, or the table has no ``file``, ``xcenter`` or
        ``ycenter`` column.
    scatter_band : `bqplot.Lines` or None
        A faint band behind the points, shown while a binned point of more
        than one image is selected: across, from the first to the last of
        the images the point is the average of; up and down, one sample
        standard deviation of those images either side of the point. None
        when there is no band on the plot.
    exclude_point : `ipywidgets.Button`
        Leaves the single-image point last clicked out of the averages of
        the binned points, or, if it is already left out, puts it back. It
        is disabled unless a single-image point is selected.
    include_all : `ipywidgets.Button`
        Puts every point that was left out back into the averages. It is
        disabled when no point is left out.
    excluded_rows : set of int
        The rows of ``table`` (each one star in one image) left out of the
        averages. They stay left out whatever is plotted. They are drawn as
        grey crosses with no error bar. When the viewer was given a file and
        the table has a ``file`` column, they are also written to a file
        beside the photometry file (named after it, ending in
        `EXCLUSIONS_SUFFIX`) each time they change, and read from it when
        the viewer is made, so they last from one session to the next. A
        point is named there by its star, image file and night.
    save_measurement : `ipywidgets.Button`
        Saves the average of the night whose point was last clicked (see
        `night_measurement`) as a row of an ECSV file beside the photometry
        file. Each night has a file of its own, named after the photometry
        file and the date of the night, with one row per star and passband;
        saving the same star and passband again replaces the row. It is
        disabled unless ``whole_night`` is ticked and the point of a night
        is selected, and does nothing but say so when the viewer was given
        a table rather than a file.
    save_status : `ipywidgets.HTML`
        What the last save did, or why it failed, beside the button.
    pan_zoom : `ipywidgets.ToggleButton`
        Lets the mouse pan (drag) and zoom (scroll) the plot.
    reset_view : `ipywidgets.Button`
        Fits the axes to the plotted points again.
    save_png : `ipywidgets.Button`
        Downloads the plot as a PNG image, named after the title.
    fit_toggle : `ipywidgets.ToggleButton`
        While it is on, a drag across the plot marks the range of time in
        which the time of a maximum or minimum is fitted (see
        `fit_extremum`). Turning it off takes the range and the fit away. It
        is off, and disabled, when the x axis is not a time.
    fit_kind, fit_degree : `ipywidgets.Dropdown`
        "Maximum" or "Minimum" of the brightness of the star, and the degree
        of the polynomial that is fitted: 2, 3 or 4.
    fit_readout : `ipywidgets.HTML`
        The fitted time and its error, or why there is none, under the buttons.
    time_label, save_time, time_status : `ipywidgets.Text`, `ipywidgets.Button`, `ipywidgets.HTML`
        A label for the fitted time (such as "primary"), the button that
        saves the time as a row of an ECSV file of the night beside the
        photometry file (one row per star, passband, kind and label), and
        what the save did. The button is disabled unless there is a fit of
        a night that can be told.
    fit_range : tuple of float or None
        The start and end of the marked range, as BJD; None if none is marked.
    fit_result : dict or None
        The fit on the plot, or None when there is none. It is of the single
        images of one star (the only one plotted, or the one whose point was
        last clicked) in the range that are not excluded. ``star_id``,
        ``passband`` and ``night`` (a key, see `night_keys`) say what was
        fitted, ``kind`` ("Maximum" or "Minimum") and ``degree`` how;
        ``bjd`` and ``bjd_error`` are the time and its error, in days;
        ``value`` is the fitted value at that time of the ``quantity``
        plotted, without the offset; ``start`` and ``end`` are the range, as
        BJD; ``rows`` are the rows of ``table`` fitted and ``excluded_rows``
        those in the range left out as excluded.
    """

    def __init__(self, photometry, source_list=None, **kwargs):
        super().__init__(**kwargs)
        self.table = self._load_photometry(photometry)
        # The images are taken to be in the folder of the photometry file.
        self._image_folder = None if isinstance(photometry, Table) else Path(photometry).parent
        # The files of saved measurements and excluded points go beside the
        # photometry file, named after it; nowhere if there is no such file.
        self._photometry_name = ""
        self._exclusions_path = None
        if self._image_folder is not None:
            self._photometry_name = Path(photometry).name
            self._exclusions_path = self._image_folder / (
                Path(photometry).stem + EXCLUSIONS_SUFFIX
            )
        if source_list is None or isinstance(source_list, Table):
            self.source_list = source_list
        else:
            self.source_list = Table.read(source_list)

        self._night_keys = night_keys(self.table)
        self._building = True

        self.passband = ipw.Dropdown(
            options=sorted({str(p) for p in self.table["passband"]}),
            description="Passband",
        )

        quantities, missing = available_quantities(self.table)
        self.quantity = ipw.Dropdown(options=quantities, description="Show")
        # Faded so that it does not compete with the controls.
        self.quantity_note = ipw.HTML(layout=ipw.Layout(max_width="420px"))

        x_choices = [
            c
            for c in X_AXIS_CHOICES
            if ("airmass" if c == "Airmass" else "bjd") in self.table.colnames
        ]
        self.x_axis = ipw.Dropdown(options=x_choices, description="X axis")

        self.night = ipw.Dropdown(
            options=[("All nights", ALL_NIGHTS)], description="Night"
        )
        self.stars = ipw.SelectMultiple(options=[], rows=10, description="Stars")
        self.offset = ipw.FloatSlider(
            min=0, max=1, step=0.01, value=0, description="Offset"
        )
        self.error_bars = ipw.Checkbox(value=True, description="Error bars")
        # A text box rather than a slider, so any width can be typed in.
        self.bin_minutes = ipw.BoundedFloatText(
            value=0,
            min=0,
            max=24 * 60,
            step=1,
            description="Bin (min)",
            tooltip="Average the points in bins this many minutes wide; 0 for no binning",
        )
        self.bin_note = ipw.HTML(
            '<span style="opacity: 0.6; font-size: 85%">'
            "Minutes per bin; 0 shows every image</span>"
        )
        self.whole_night = ipw.Checkbox(
            value=False,
            description="One point per night",
            tooltip="Average each whole night into one point",
        )
        self.title = ipw.Text(description="Title")

        self._missing = missing
        self._update_night_options()
        self._update_star_options(default=True)

        self.x_scale = LinearScale()
        self.y_scale = LinearScale()
        # On the same scale as the bottom axis, so its ticks stay with the
        # points when the plot is panned or zoomed. No grid lines: the bottom
        # axis already draws them, and these ticks are in other places.
        self.utc_axis = _TickValuesLastAxis(
            scale=self.x_scale, side="top", label="", grid_lines="none", visible=False
        )
        self._bottom_axis = _TickValuesLastAxis(scale=self.x_scale, label="", num_ticks=6)
        self.figure = Figure(
            marks=[],
            axes=[
                self._bottom_axis,
                Axis(scale=self.y_scale, orientation="vertical", label=""),
                self.utc_axis,
            ],
            title="",
            legend_location="top-right",
            min_aspect_ratio=1.2,
            fig_margin=dict(PLOT_MARGIN),
            # bqplot's own toolbar is left out: its reset button puts back
            # the axis ranges from when pan/zoom was first switched on, which
            # are stale once another star or quantity has been plotted.
            display_toolbar=False,
        )
        # The width is set on the box the figure is in (see below); the
        # figure fills it, so that it narrows with a narrow window.
        self.figure.layout.width = "100%"
        self.figure.layout.height = PLOT_HEIGHT

        self._pan_zoom = PanZoom(scales={"x": [self.x_scale], "y": [self.y_scale]})
        # A figure has only one interaction, so this one is always it, and
        # hands the mouse on to pan/zoom (as its ``next``) when that is on.
        self._mouse = MouseInteraction(
            x_scale=self.x_scale,
            y_scale=self.y_scale,
            events=["mousemove", "mouseleave", "click"],
            move_throttle=CURSOR_THROTTLE,
        )
        self._mouse.on_msg(self._on_mouse)
        self.figure.interaction = self._mouse
        # A drag across the plot marks the range of a fit (see `_drag_to`).
        # The interaction's own drag events do not work with the bqplot
        # these notebooks need, so ipyevents says when the button goes down;
        # the interaction says where the mouse is (``_cursor``, in pixels
        # and on the x axis; None when it is off the plot) and when the
        # drag ends.
        self._cursor = self._drag = None
        self._press = ipyevents.Event(source=self.figure, watched_events=["mousedown"])
        self._press.on_dom_event(self._on_press)
        self.cursor_readout = ipw.HTML()
        self.point_readout = ipw.HTML()
        cutout_pixels = f"{CUTOUT_SIZE * CUTOUT_ZOOM}px"
        # Its size is fixed, and it is hidden rather than removed, so that
        # nothing around it moves when it comes and goes.
        self.cutout = ipw.Image(
            format="png",
            layout=ipw.Layout(
                width=cutout_pixels,
                height=cutout_pixels,
                flex="0 0 auto",
                margin="4px 0 0 8px",
                visibility="hidden",
            ),
        )
        if self._image_folder is None or not {"file", "xcenter", "ycenter"} <= set(
            self.table.colnames
        ):
            self.cutout.layout.display = "none"
        # What was plotted, for finding the point that is clicked on: one
        # entry per scatter mark (see `_redraw`).
        self._series = []
        self.scatter_band = None
        self.excluded_rows = set()
        # The row of the table of the single-image point last clicked, or
        # None when none is selected.
        self._selected_row = None
        button_layout = ipw.Layout(width="auto")
        self.exclude_point = ipw.Button(
            description="Exclude point",
            tooltip="Leave the point you clicked out of the averages of the binned points",
            disabled=True,
            layout=button_layout,
        )
        self.include_all = ipw.Button(
            description="Include all points",
            tooltip="Put every excluded point back into the averages",
            disabled=True,
            layout=button_layout,
        )
        self.exclude_buttons = ipw.HBox([self.exclude_point, self.include_all])
        # The star and night of the point last clicked, when it is the
        # average of a whole night; None otherwise.
        self._selected_night = None
        self.save_measurement = ipw.Button(
            description="Save measurement",
            icon="save",
            tooltip=SAVE_TOOLTIP_OFF,
            disabled=True,
            layout=button_layout,
        )
        self.save_status = ipw.HTML(layout=ipw.Layout(margin="0 0 0 8px"))
        self.save_row = ipw.HBox(
            [self.save_measurement, self.save_status],
            layout=ipw.Layout(flex_flow="row wrap", align_items="center"),
        )
        self.pan_zoom = ipw.ToggleButton(
            value=False,
            description="Pan/zoom",
            icon="arrows",
            tooltip="Drag to pan, scroll to zoom",
            layout=button_layout,
        )
        self.reset_view = ipw.Button(
            description="Reset view",
            icon="refresh",
            tooltip="Fit the axes to the plotted points",
            layout=button_layout,
        )
        self.save_png = ipw.Button(
            description="Save PNG",
            icon="camera",
            tooltip="Download the plot as an image",
            layout=button_layout,
        )
        self.view_buttons = ipw.HBox([self.pan_zoom, self.reset_view, self.save_png])
        self.fit_toggle = ipw.ToggleButton(
            value=False,
            description="Fit max/min",
            icon="arrows-h",
            tooltip="Drag across the plot to mark the range of time to fit",
            layout=button_layout,
        )
        narrow = ipw.Layout(width="100px")
        self.fit_kind = ipw.Dropdown(options=["Maximum", "Minimum"], layout=narrow)
        self.fit_degree = ipw.Dropdown(
            options=[("Parabola", 2), ("Degree 3", 3), ("Degree 4", 4)], layout=narrow
        )
        self.time_label = ipw.Text(placeholder="Label", layout=narrow)
        self.save_time = ipw.Button(
            description="Save time",
            icon="save",
            tooltip="Save the fitted time, with the label beside it",
            disabled=True,
            layout=button_layout,
        )
        self.time_status = ipw.HTML(layout=ipw.Layout(margin="0 0 0 8px"))
        self.fit_row = ipw.HBox(
            [self.fit_toggle, self.fit_kind, self.fit_degree, self.time_label, self.save_time,
             self.time_status],
            layout=ipw.Layout(flex_flow="row wrap", align_items="center"),
        )
        self.fit_readout = ipw.HTML()
        self.fit_range = self.fit_result = None
        # What the fit has put on the plot (the band of the range first), and
        # the star whose point was last clicked, to fit when several are plotted.
        self._fit_marks, self._fit_star = [], None
        # The band of the range and the line at the fitted time are drawn from
        # 0 to 1 on this, not on the y axis, so that they always run from the
        # bottom of the plot to the top (and past the room bqplot leaves there).
        self._full_height = LinearScale(min=0.1, max=0.9)
        # No wider than PLOT_WIDTH, but free to shrink: a plot of fixed width
        # is cut off on the right when the window is narrower than it is.
        # The picture of the star goes beside the readouts and buttons, not
        # under them: it is taller than the readouts, and would push the
        # buttons down whenever it appeared. The buttons sit at the bottom of
        # the room it takes, so that they stay put as the text above them
        # comes, goes and wraps. When the plot is too narrow for the buttons
        # to fit beside the picture, the picture goes under them instead,
        # whether or not it is showing, so that it is always in one place.
        self.readouts = ipw.VBox(
            [
                self.cursor_readout,
                self.point_readout,
                self.exclude_buttons,
                self.save_row,
                self.view_buttons,
                # Last, so that no button moves when what it says gets longer.
                self.fit_row,
                self.fit_readout,
            ],
            layout=ipw.Layout(
                flex=f"1 1 {READOUTS_MIN_WIDTH}", min_width="0", justify_content="space-between"
            ),
        )
        self.plot = ipw.VBox(
            [self.figure, ipw.HBox([self.readouts, self.cutout], layout=ipw.Layout(flex_flow="row wrap"))],
            layout=ipw.Layout(flex=f"0 1 {PLOT_WIDTH}", min_width=PLOT_MIN_WIDTH),
        )

        controls = [
            self.passband,
            self.quantity,
            self.quantity_note,
            self.x_axis,
            self.night,
            self.stars,
            self.offset,
            self.error_bars,
            self.bin_minutes,
            self.bin_note,
            self.whole_night,
            self.title,
        ]
        if len(night_options(self._night_keys)) < 2:
            controls.remove(self.night)
        if "bjd" not in self.table.colnames:
            # Binning is in time, so it needs the times; and a measurement
            # that is saved is of a night, which is a bin. So does a fit.
            controls.remove(self.bin_minutes)
            controls.remove(self.bin_note)
            controls.remove(self.whole_night)
            self.save_row.layout.display = "none"
            self.fit_row.layout.display = "none"
        self.controls = ipw.VBox(controls)
        self.children = [self.plot, self.controls]
        # The controls drop below the plot when there is no room beside it,
        # and only then does the plot start to narrow.
        self.layout.flex_flow = "row wrap"

        self._building = False
        self._update_note()
        self.passband.observe(self._on_passband, names="value")
        for widget in (
            self.quantity,
            self.x_axis,
            self.night,
            self.stars,
            self.offset,
            self.error_bars,
            self.bin_minutes,
            self.whole_night,
        ):
            widget.observe(self._on_change, names="value")
        self.title.observe(self._on_title, names="value")
        self.pan_zoom.observe(self._on_pan_zoom, names="value")
        self.fit_toggle.observe(self._on_fit_toggle, names="value")
        for widget in (self.fit_kind, self.fit_degree):
            widget.observe(lambda change: self._fit(), names="value")
        # Panning and zooming change the range in the browser; the BJD and
        # UTC ticks are chosen here, so they have to be chosen again when it
        # does.
        self.x_scale.observe(lambda change: self._update_time_ticks(), names=["min", "max"])
        self.reset_view.on_click(lambda button: self.fit_axes())
        self.exclude_point.on_click(lambda button: self._toggle_exclusion())
        self.include_all.on_click(lambda button: self._include_all())
        self.save_measurement.on_click(lambda button: self._save_measurement())
        self.save_time.on_click(lambda button: self._save_time())
        self.save_png.on_click(
            lambda button: self.figure.save_png(png_file_name(self.title.value))
        )
        self._redraw()
        # After the first draw, which hides what is said beside the save
        # button: this may have something to say there.
        self._load_exclusions()

    @staticmethod
    def _load_photometry(photometry):
        """Read the photometry file if given a path, and make sure of a bjd."""
        if isinstance(photometry, Table):
            table = photometry
        else:
            from stellarphot import PhotometryData

            table = PhotometryData.read(photometry)
        if "bjd" not in table.colnames and hasattr(table, "add_bjd_col"):
            table.add_bjd_col()
        return table

    def _passband_rows(self):
        """Mask of the rows of the table in the chosen passband."""
        return np.asarray(self.table["passband"]).astype(str) == self.passband.value

    def _passband_table(self):
        """The rows of the table in the chosen passband."""
        return self.table[self._passband_rows()]

    def _reference_bjd(self, night):
        """
        The BJD that is hour zero of "Hours since first image".

        It is the first image of ``night`` in the whole file, whatever the
        passband, so that the passbands line up; or the first image of the
        whole file when every night is shown.
        """
        if "bjd" not in self.table.colnames:
            return None
        bjd = _as_float_array(self.table["bjd"])
        if night != ALL_NIGHTS:
            bjd = bjd[self._night_keys == night]
        if not np.isfinite(bjd).any():
            return None
        return np.nanmin(bjd)

    def _update_night_options(self):
        """Offer the nights in the passband, keeping the chosen one if it is there."""
        old = self.night.value
        options = [("All nights", ALL_NIGHTS)]
        options += night_options(self._night_keys[self._passband_rows()])
        self.night.options = options
        self.night.value = old if old in {key for _, key in options} else ALL_NIGHTS

    def _update_note(self):
        """Say which quantities are not on offer, and why."""
        notes = [
            f"{label} not available: no {column} column in the file"
            for label, column in self._missing.items()
        ]
        quantity = self.quantity.value
        if quantity is not None:
            error_col = QUANTITIES[quantity][1]
            if error_col not in self.table.colnames:
                notes.append(
                    f"{quantity}: no {error_col} column in the file, "
                    "so error bars are not available"
                )
        self.quantity_note.value = (
            '<span style="opacity: 0.6; font-size: 85%">' + "<br>".join(notes) + "</span>"
        )

    def _update_star_options(self, default=False):
        """Refresh the star list for the passband, keeping what is still there."""
        old = set(self.stars.value)
        options = star_options(self._passband_table(), self.source_list)
        present = {star_id for _, star_id in options}
        if default:
            selected = default_stars(options, self.source_list)
        else:
            selected = tuple(s for s in sorted(old) if s in present)
            if not selected:
                selected = default_stars(options, self.source_list)
        self.stars.options = options
        self.stars.value = selected

    def _on_passband(self, change):
        # Changing the options fires the star observer with a selection
        # that does not match them yet, so hold off drawing until it is done.
        self._building = True
        try:
            self._update_night_options()
            self._update_star_options()
        finally:
            self._building = False
        self._redraw()

    def _on_title(self, change):
        self.figure.title = change["new"]

    def _on_change(self, change):
        if change["owner"] is self.quantity:
            self._update_note()
        if change["owner"] is self.whole_night:
            # The width of the bins means nothing while a night is one bin.
            self.bin_minutes.disabled = bool(change["new"])
        self._redraw()

    def _on_pan_zoom(self, change):
        self._mouse.next = self._pan_zoom if change["new"] else None

    def _on_mouse(self, interaction, content, buffers):
        """
        Show where the mouse cursor is, from a message sent by the browser.

        Parameters
        ----------
        interaction : `bqplot_image_gl.interacts.MouseInteraction`
            The interaction that sent the message.
        content : dict
            The message: ``event`` is what the mouse did, ``domain`` has the
            ``x`` and ``y`` of the cursor on the axes, and ``pixel`` has
            them in pixels.
        buffers : list
            Not used.
        """
        domain = content.get("domain", {})
        x, y = domain.get("x"), domain.get("y")
        event = content.get("event")
        pixel = content.get("pixel", {})
        on_plot = event != "mouseleave" and x is not None and y is not None
        self._cursor = (pixel.get("x"), x) if on_plot else None
        marked = self._drag_to(self._cursor, done=event != "mousemove")
        if event == "click":
            # The click that ends a drag across the plot is not on a point.
            if on_plot and not marked:
                self._pick_point(x, y, pixel)
            return
        if event != "mousemove" or not on_plot:
            # Hidden rather than emptied, so that it keeps its height (it can
            # wrap onto more than one line) and the buttons under it do not jump.
            self.cursor_readout.layout.visibility = "hidden"
            return
        self._show(self.cursor_readout, f"{self._x_text(x)}; {self.quantity.value} = {y:.4f}")

    def _on_fit_toggle(self, change):
        if change["new"]:
            # A drag cannot both mark a range and pan the plot.
            self.pan_zoom.value = False
        else:
            # A drag that is under way is over too.
            self.fit_range = self._drag = None
        self._fit()

    def _on_press(self, event):
        """Note where a drag that may mark a fit range starts, from ipyevents' ``event``."""
        starts = (
            self.fit_toggle.value
            and not self.pan_zoom.value
            and event.get("buttons") == 1
            and self._cursor is not None
        )
        # Where the drag started, and whether it has marked a range yet.
        self._drag = [self._cursor, False] if starts else None

    def _drag_to(self, here, done):
        """
        Mark the range of time to fit as the mouse is dragged across the plot.

        A drag of a few pixels marks nothing, so that it stays a click. Only
        the band follows the mouse; the fit is done when the drag is over.

        Parameters
        ----------
        here : tuple or None
            Where the mouse is, in pixels and on the x axis; None if off the plot.
        done : bool
            True if the button was let go (a click) or the mouse left the plot.

        Returns
        -------
        bool
            True if the mouse was marking a range.
        """
        if self._drag is None or not self.fit_toggle.value:
            return False
        (start_pixel, start_x), marking = self._drag
        if here is not None and (marking or abs(here[0] - start_pixel) > CLICK_TOLERANCE):
            low, high = sorted((start_x, here[1]))
            offset, scale = self._time_axis()
            self.fit_range = (offset + low / scale, offset + high / scale)
            if marking and not done:
                self._fit_marks[0].x = [low, high, high, low]
            else:
                self._fit(dragging=not done)
            marking = True
        elif marking and done:
            self._fit()
        self._drag = None if done else [self._drag[0], marking]
        return marking

    @staticmethod
    def _show(readout, text):
        """Put ``text`` in ``readout`` and make sure it can be seen."""
        # Lines closer than ipywidgets' own spacing, for when it wraps in a
        # narrow window.
        readout.value = f'<div style="line-height: 1.4">{text}</div>'
        readout.layout.visibility = "visible"

    def _x_text(self, x):
        """
        The x value written out with the label of the x axis.

        Parameters
        ----------
        x : float
            A value on the x axis.

        Returns
        -------
        str
            The label and the value: BJD to five decimal places, anything
            else to four.
        """
        # Five places of a day is about a second.
        places = 5 if self.x_axis.value == "BJD" else 4
        return f"{self._bottom_axis.label} = {x:.{places}f}"

    def _pick_point(self, x, y, pixel):
        """
        Show the value of the plotted point nearest a click, if one is close.

        Parameters
        ----------
        x, y : float
            Where the click was, on the axes.
        pixel : dict
            Where the click was in pixels, ``x`` from the left of the plot and
            ``y`` from the top.
        """
        # The browser does not say how big the plot is, but the click is as
        # many pixels from the left (top) edge as its x (y) is from the end
        # of the axis there, which gives the pixels per unit of each axis.
        y_top = self.y_scale.min if self.y_scale.reverse else self.y_scale.max
        try:
            x_scale = pixel["x"] / (x - self.x_scale.min)
            y_scale = pixel["y"] / abs(y - y_top)
        except (KeyError, TypeError, ZeroDivisionError):
            return
        best = night = None
        for series in self._series:
            mark = series[0]
            distance = np.hypot((mark.x - x) * x_scale, (mark.y - y) * y_scale)
            if not distance.size:
                continue
            nearest = (distance.min(), int(np.argmin(distance)), series)
            if best is None or nearest[0] < best[0]:
                best, night = nearest, None
            elif nearest[0] == best[0] and series[7] is not None and best[2][7] is None:
                # The point of a night of one image is where that image is.
                # Only of the same star: another star can be there as well.
                if night is None and series[6] == best[2][6]:
                    night = nearest
        if best is None or best[0] > CLICK_TOLERANCE:
            return
        self._select(best[2], best[1])
        if night is not None:
            # The image is selected, to be excluded; its night can be saved.
            self._select_night(night[2][6], night[2][7][night[1]])

    def _select(self, series, i):
        """
        Outline one plotted point, and show what it is under the plot.

        Parameters
        ----------
        series : tuple
            The entry of ``self._series`` the point is in (see `_add_series`).
        i : int
            Which point of it.
        """
        mark, label, values, errors, files, rows, star_id, nights, spread = series
        self._shade_scatter(mark, i, spread)
        self._selected_row = None if rows is None else int(rows[i])
        self._select_night(star_id, None if nights is None else nights[i])
        excluded = self._selected_row in self.excluded_rows
        self.exclude_point.disabled = self._selected_row is None
        self.exclude_point.description = "Include point" if excluded else "Exclude point"
        self.exclude_point.tooltip = (
            "Put the point you clicked back into the averages of the binned points"
            if excluded
            else "Leave the point you clicked out of the averages of the binned points"
        )
        for other in self._series:
            other[0].selected = [i] if other[0] is mark else None
        text = f"{self.quantity.value} = {values[i]:.4f}"
        if errors is not None and np.isfinite(errors[i]):
            text += f" \u00b1 {errors[i]:.4f}"
        text += f" at {self._x_text(mark.x[i])}"
        if files is not None:
            # Escaped: the text is shown as HTML, and a file name can have & or < in it.
            text += f"; file {html.escape(str(files[i]))}"
            if rows is not None:
                note = self._show_cutout(files[i], rows[i])
                if note:
                    text += f" ({note})"
        else:
            self._hide_cutout()
        if excluded:
            text += "; excluded from the averages"
        if len(self._series) > 1:
            text = f"{label}: {text}"
        self._show(self.point_readout, text)
        if star_id != self._fit_star:
            self._fit_star = star_id
            self._fit()

    def _select_night(self, star_id, night):
        """
        Make one night of one star the night the save button saves.

        Parameters
        ----------
        star_id : int or None
            The star.
        night : int or None
            The night, as a key (see `night_keys`). None, or the key of a
            night that cannot be told (which has no date to name a file
            after), switches the save button off.
        """
        can_save = night is not None and night >= 0
        self._selected_night = (int(star_id), int(night)) if can_save else None
        self.save_measurement.disabled = not can_save
        self.save_measurement.tooltip = SAVE_TOOLTIP_ON if can_save else SAVE_TOOLTIP_OFF

    def _toggle_exclusion(self):
        """
        Leave the selected point out of the averages, or put it back.

        The plot is drawn again, and the same point selected afterwards, so
        that it can be seen to have changed.
        """
        row = self._selected_row
        if row is None:
            return
        self.excluded_rows ^= {row}
        self._redraw()
        self._reselect(row)
        self._write_exclusions()

    def _include_all(self):
        """Put every excluded point back into the averages, keeping the selection."""
        row = self._selected_row
        self.excluded_rows = set()
        self._redraw()
        self._reselect(row)
        self._write_exclusions()

    def _reselect(self, row):
        """
        Select the plotted single-image point of a row of the table again.

        Parameters
        ----------
        row : int or None
            The row; nothing is selected if it is None or not plotted.
        """
        if row is None:
            return
        for series in self._series:
            rows = series[5]
            if rows is not None:
                found = np.flatnonzero(rows == row)
                if found.size:
                    self._select(series, int(found[0]))
                    return

    def _hide_cutout(self):
        """Hide the picture of the star, keeping its place in the layout."""
        self.cutout.layout.visibility = "hidden"
        self.cutout.value = b""

    def _show_cutout(self, file_name, row):
        """
        Show the star of one row of the table in its image, if it can be.

        Parameters
        ----------
        file_name : str
            The image file of the row, looked for in the folder of the
            photometry file.
        row : int
            The row of ``self.table``, for the position of the star and the
            radius of the aperture.

        Returns
        -------
        str or None
            A short note for the click text when there is a file to look
            for but no picture to show; None otherwise.
        """
        self._hide_cutout()
        if self.cutout.layout.display == "none":
            return None
        x = _pixel_value(self.table["xcenter"], row)
        y = _pixel_value(self.table["ycenter"], row)
        if x is None or y is None:
            return "no position of the star in its image"
        path = self._image_folder / Path(file_name).name
        if not path.is_file():
            return "image not found beside the photometry file"
        try:
            cutout, x, y = read_cutout(path, x, y)
        except (OSError, ValueError, TypeError):
            return "image could not be read"
        if cutout is None:
            return "star is not on the image"
        radius = None
        if "aperture" in self.table.colnames:
            radius = _pixel_value(self.table["aperture"], row)
        self.cutout.value = cutout_png(cutout, x, y, radius)
        self.cutout.layout.visibility = "visible"
        return None

    def _redraw(self):
        """Rebuild the marks of the figure from the current controls."""
        if self._building:
            return
        quantity = self.quantity.value
        choice = self.x_axis.value
        selected = list(self.stars.value)
        # A time cannot be fitted when the x axis is airmass.
        self.fit_toggle.disabled = choice not in X_AXIS_CHOICES[:2]
        if self.fit_toggle.disabled:
            self.fit_toggle.value = False
        self.figure.title = self.title.value
        # The point clicked on may not be plotted any more. Hidden, not
        # emptied, for the same reason as the cursor readout.
        self.point_readout.layout.visibility = "hidden"
        # What was saved may not be what is plotted any more.
        self.save_status.layout.visibility = "hidden"
        self._hide_cutout()
        # Taken off the plot, and closed, with the other marks below.
        self.scatter_band = None
        self._series = []
        self._selected_row = None
        self._select_night(None, None)
        self.exclude_point.disabled = True
        self.exclude_point.description = "Exclude point"
        self.include_all.disabled = not self.excluded_rows
        if quantity is None or choice is None:
            self._install_marks([])
            return

        _, _, is_magnitude = QUANTITIES[quantity]
        self.y_scale.reverse = is_magnitude

        night = self.night.value
        in_band = self._passband_rows()
        data = self.table[in_band]
        x_all, x_label = x_axis_values(data, choice, self._reference_bjd(night))
        # The whole passband goes in, so that each star is scaled by its
        # median over every night, not only the night on show.
        y_all, err_all = quantity_values(data, quantity)
        ids = np.asarray(data["star_id"]).astype(int)
        files_all = np.asarray(data["file"]).astype(str) if "file" in data.colnames else None
        # Row of the whole table each row of ``data`` is.
        table_rows_all = np.flatnonzero(in_band)
        if night == ALL_NIGHTS:
            in_night = np.ones(len(data), dtype=bool)
        else:
            in_night = self._night_keys[in_band] == night
        self.figure.axes[0].label = x_label
        self.figure.axes[1].label = quantity

        # With several nights on the plot, each gets a marker of its own.
        night_marker = {}
        if night == ALL_NIGHTS:
            nights = [key for _, key in self.night.options if key != ALL_NIGHTS]
            if len(nights) > 1:
                night_marker = {key: MARKERS[i % len(MARKERS)] for i, key in enumerate(nights)}
        keys = self._night_keys[in_band]
        if "bjd" in data.colnames:
            bjd_all = _as_float_array(data["bjd"])
            whole_night = bool(self.whole_night.value)
            # A bin with no end holds the whole night (see `bin_points`).
            bin_minutes = np.inf if whole_night else self.bin_minutes.value
        else:
            bjd_all = np.full(len(data), np.nan)
            whole_night = False
            bin_minutes = 0

        show_errors = self.error_bars.value and err_all is not None
        marks = []
        # Unbinned points, drawn first so that every star's bins are on top.
        faded = []
        # Excluded points, drawn last so that they are not hidden under bins.
        excluded = []
        for i, star_id in enumerate(selected):
            rows = (ids == star_id) & in_night
            x = x_all[rows]
            # The y axis of a magnitude plot is reversed, so subtract to
            # move each successive star up on the screen.
            shift = -i * self.offset.value if is_magnitude else i * self.offset.value
            y = y_all[rows] + shift
            err = err_all[rows] if err_all is not None else None
            good = np.isfinite(x) & np.isfinite(y)
            x, y = x[good], y[good]
            star_keys = keys[rows][good]
            if err is not None:
                err = err[good]
            files = files_all[rows][good] if files_all is not None else None
            table_rows = table_rows_all[rows][good]
            bjd = bjd_all[rows][good]
            color = COLORS[i % len(COLORS)]
            label = next(lab for lab, sid in self.stars.options if sid == star_id)
            # Points left out of the averages are drawn on their own, as grey
            # crosses with no error bar, and everything below goes on
            # without them.
            out = np.isin(table_rows, list(self.excluded_rows))
            # The bins start where they would with every point in.
            timed = np.isfinite(bjd)
            night_starts = {
                key: bjd[timed & (star_keys == key)].min()
                for key in np.unique(star_keys[timed])
            }
            if out.any():
                scatter = Scatter(
                    x=x[out],
                    y=y[out],
                    scales={"x": self.x_scale, "y": self.y_scale},
                    colors=[EXCLUDED_COLOR],
                    marker=EXCLUDED_MARKER,
                    display_legend=False,
                    default_size=EXCLUDED_SIZE,
                    selected_style=SELECTED_STYLE,
                )
                excluded.append(scatter)
                self._add_series(
                    scatter,
                    f"{label}, excluded",
                    shift,
                    None if err is None else err[out],
                    None if files is None else files[out],
                    table_rows[out],
                    star_id,
                )
                keep = ~out
                x, y, star_keys, bjd, table_rows = (
                    x[keep], y[keep], star_keys[keep], bjd[keep], table_rows[keep]
                )
                if err is not None:
                    err = err[keep]
                if files is not None:
                    files = files[keep]
            if bin_minutes and bin_minutes > 0:
                # Every image stays on the plot, faded, behind the bins.
                scatter = Scatter(
                    x=x,
                    y=y,
                    scales={"x": self.x_scale, "y": self.y_scale},
                    colors=[color],
                    opacities=[UNBINNED_OPACITY],
                    marker=MARKERS[0],
                    display_legend=False,
                    default_size=16,
                    selected_style=SELECTED_STYLE,
                )
                faded.append(scatter)
                self._add_series(
                    scatter, f"{label}, single image", shift, err, files, table_rows, star_id
                )
                if show_errors:
                    faded.append(self._error_bars(x, y, err, color, UNBINNED_OPACITY))
                # A bin is of several images, so it has no one file.
                files = table_rows = None
            spread = None
            if bin_minutes and bin_minutes > 0:
                spread = bin_spread(bjd, x, y, star_keys, bin_minutes, night_starts)
            x, y, err, star_keys = bin_points(
                bjd, x, y, err, star_keys, bin_minutes, night_starts
            )
            if night_marker:
                groups = [
                    (star_keys == key, f"{label}, {night_label(key)}", marker)
                    for key, marker in night_marker.items()
                    if (star_keys == key).any()
                ]
            else:
                groups = [(np.ones(x.size, dtype=bool), label, MARKERS[0])]
            for in_group, group_label, marker in groups:
                scatter = Scatter(
                    x=x[in_group],
                    y=y[in_group],
                    scales={"x": self.x_scale, "y": self.y_scale},
                    colors=[color],
                    labels=[group_label],
                    marker=marker,
                    display_legend=True,
                    default_size=24,
                    selected_style=SELECTED_STYLE,
                )
                marks.append(scatter)
                self._add_series(
                    scatter,
                    group_label,
                    shift,
                    None if err is None else err[in_group],
                    None if files is None else files[in_group],
                    None if table_rows is None else table_rows[in_group],
                    star_id,
                    star_keys[in_group] if whole_night else None,
                    None if spread is None else tuple(part[in_group] for part in spread),
                )
            if show_errors:
                marks.append(self._error_bars(x, y, err, color))
        self._install_marks(faded + marks + excluded)
        self.fit_axes()

    def _add_series(
        self,
        scatter,
        label,
        shift,
        errors,
        files=None,
        rows=None,
        star_id=None,
        nights=None,
        spread=None,
    ):
        """
        Keep what is needed to show the value of a point of ``scatter`` when it is clicked.

        Parameters
        ----------
        scatter : `bqplot.Scatter`
            The plotted points.
        label : str
            Which star (and night, or single images) they are.
        shift : float
            How far the points were moved up or down by the offset; the value
            shown is the one measured, without it.
        errors : numpy.ndarray or None
            The error of each point, or None if there are none.
        files : numpy.ndarray or None, optional
            The name of the image file each point is from; None if the
            points are bins of several images or the table has no file names.
        rows : numpy.ndarray or None, optional
            The row of the table each point is from; None if the points are
            bins of several images.
        star_id : int or None, optional
            The star the points are of.
        nights : numpy.ndarray or None, optional
            The night (see `night_keys`) each point is the average of; None
            unless each point is a whole night.
        spread : tuple of numpy.ndarray or None, optional
            For points that are bins of several images, where on the x axis
            the images of each start and end and the scatter of their
            values (see `bin_spread`); None if each point is one image.
        """
        self._series.append(
            (scatter, label, scatter.y - shift, errors, files, rows, star_id, nights, spread)
        )

    def _shade_scatter(self, mark, i, spread):
        """
        Shade the scatter of the images a binned point is the average of.

        The band runs from the first to the last of those images, and one
        sample standard deviation of their values either side of the point.
        It is put behind every other mark. A band already on the plot is
        taken off, and none is put on for a point that is one image.

        Parameters
        ----------
        mark : `bqplot.Scatter`
            The plotted points the selected point is one of.
        i : int
            Which point of it.
        spread : tuple of numpy.ndarray or None
            What `_add_series` was given for the points of ``mark``.
        """
        old = self.scatter_band
        band = None
        if spread is not None and np.isfinite(spread[2][i]):
            low, high, scatter = (float(part[i]) for part in spread)
            middle = float(mark.y[i])
            band = Lines(
                x=[low, high, high, low],
                y=[middle - scatter, middle - scatter, middle + scatter, middle + scatter],
                scales={"x": self.x_scale, "y": self.y_scale},
                fill="inside",
                close_path=True,
                fill_colors=list(mark.colors),
                fill_opacities=[SCATTER_BAND_OPACITY],
                # Only the fill is wanted, not a line round it. The line is
                # hidden by its width and not its opacity: bqplot draws this
                # fill as part of the line, so the two fade together.
                stroke_width=0,
                display_legend=False,
            )
        self.scatter_band = band
        if band is None and old is None:
            return
        others = [m for m in self.figure.marks if m is not old]
        self.figure.marks = ([] if band is None else [band]) + others
        if old is not None:
            old.close()

    def _time_axis(self):
        """The ``offset, scale`` that put a BJD at ``(bjd - offset) * scale`` on a time axis."""
        if self.x_axis.value == "BJD":
            return BJD_OFFSET, 1
        return self._reference_bjd(self.night.value), 24

    def _fit(self, dragging=False):
        """
        Draw the marked range and the time fitted in it, and say what it is.

        Whatever an earlier fit drew is taken off the plot first. The band
        of the range goes behind the other marks and the rest in front.

        Parameters
        ----------
        dragging : bool, optional
            True while the range is still being dragged; nothing is fitted
            until the mouse is let go.
        """
        old, self._fit_marks, self.fit_result = self._fit_marks, [], None
        text = "Drag across the plot to mark the range of time to fit"
        if self.fit_range is not None:
            offset, scale = self._time_axis()
            start, end = ((bjd - offset) * scale for bjd in self.fit_range)
            # Drawn as `_shade_scatter` draws its band.
            band = Lines(
                x=[start, end, end, start],
                y=[0, 0, 1, 1],
                scales={"x": self.x_scale, "y": self._full_height},
                fill="inside",
                close_path=True,
                fill_colors=[FIT_COLOR],
                fill_opacities=[SCATTER_BAND_OPACITY],
                stroke_width=0,
            )
            self._fit_marks = [band]
            text = "Let go of the mouse to fit this range" if dragging else self._fit_time()
        self._show(self.fit_readout, text)
        # A night that cannot be told has no file to be saved in.
        self.save_time.disabled = self.fit_result is None or self.fit_result["night"] < 0
        # What was saved may not be what is fitted any more.
        self.time_status.layout.visibility = "hidden"
        if not self.fit_toggle.value:
            self.fit_readout.layout.visibility = "hidden"
        others = [m for m in self.figure.marks if m not in old]
        self.figure.marks = self._fit_marks[:1] + others + self._fit_marks[1:]
        for mark in old:
            mark.close()

    def _fit_time(self):
        """
        Fit the time of maximum or minimum of one star in the marked range.

        The single images of the star in the range that are not excluded are
        fitted (see `fit_extremum`), at their BJD whatever the x axis shows.
        The curve, a dashed line at the fitted time and a ring round the
        brightest (or faintest) image are added to what `_fit` draws, and
        ``fit_result`` is set.

        Returns
        -------
        str
            What to say under the plot: the time, or why there is none.
        """
        stars = list(self.stars.value)
        star = stars[0] if len(stars) == 1 else self._fit_star
        # The single images of the star: points that are bins have no rows.
        parts = [s for s in self._series if s[6] == star and s[5] is not None]
        if not parts:
            return "Click a point of the star to fit"
        rows = np.concatenate([s[5] for s in parts])
        plotted = np.concatenate([s[0].y for s in parts])
        values = np.concatenate([s[2] for s in parts])
        bjd = _as_float_array(self.table["bjd"])[rows]
        start, end = self.fit_range
        in_range = (bjd >= start) & (bjd <= end)
        out = np.isin(rows, list(self.excluded_rows))
        use = in_range & ~out
        errors = None
        if parts[0][3] is not None:
            errors = np.concatenate([s[3] for s in parts])
            # An image with no error cannot be weighted, so it is left out.
            use &= errors > 0
            errors = errors[use]
        if np.unique(self._night_keys[rows[use]]).size > 1:
            # A curve through two nights turns in the daytime between them.
            return "The range covers more than one night: drag across one night only"
        kind, degree = self.fit_kind.value, self.fit_degree.value
        # A star is brightest where its magnitude is least.
        highest = (kind == "Maximum") != QUANTITIES[self.quantity.value][2]
        fit = fit_extremum(bjd[use], values[use], errors, degree, highest)
        if fit is None:
            return (
                f"No {kind.lower()} found in the {use.sum()} images of this range: "
                "pick a different range"
            )
        time, error, value, curve_times, curve_values = fit
        extreme = np.flatnonzero(use)[(np.argmax if highest else np.argmin)(values[use])]
        offset, scale = self._time_axis()
        scales = {"x": self.x_scale, "y": self.y_scale}
        full = {"x": self.x_scale, "y": self._full_height}
        red = [FIT_COLOR]
        # The curve is moved up or down by the offset of the star, as its points are.
        curve_y = curve_values + (plotted - values)[extreme]
        ring_x = [(bjd[extreme] - offset) * scale]
        self._fit_marks += [
            Lines(x=(curve_times - offset) * scale, y=curve_y, scales=scales, colors=red, stroke_width=2),
            Lines(x=[(time - offset) * scale] * 2, y=[0, 1], scales=full, colors=red, line_style="dashed"),
            Scatter(x=ring_x, y=plotted[[extreme]], scales=scales, fill=False, stroke=FIT_COLOR,
                    default_size=250),
        ]
        self.fit_result = {
            "star_id": int(star), "passband": str(self.passband.value),
            "night": int(self._night_keys[rows[extreme]]),
            "kind": kind, "degree": degree, "bjd": time, "bjd_error": error,
            "quantity": self.quantity.value, "value": value, "start": start, "end": end,
            "rows": rows[use], "excluded_rows": rows[in_range & out],
        }
        label = next(lab for lab, sid in self.stars.options if sid == star).strip()
        minutes = (bjd[extreme] - time) * 1440
        return (
            f"{kind} of star {html.escape(label)} at BJD {time:.5f} ± {error:.5f} "
            f"({error * 1440:.1f} minutes), from {use.sum()} images and a curve of "
            f"degree {degree}. The {'brightest' if kind == 'Maximum' else 'faintest'} "
            f"image, ringed, is {abs(minutes):.1f} minutes "
            f"{'after' if minutes > 0 else 'before'} that."
        )

    def _exclusion_keys(self, rows):
        """
        What names some rows of the table in the file of excluded points.

        Parameters
        ----------
        rows : iterable of int
            Rows of ``table``.

        Returns
        -------
        list of tuple
            The star, image file and night (its date; ``""`` if it cannot be
            told) of each row. The night is there because the images of
            different nights can have the same names.
        """
        ids = np.asarray(self.table["star_id"]).astype(int)
        files = np.asarray(self.table["file"]).astype(str)
        dates = {key: night_label(key) if key >= 0 else "" for key in np.unique(self._night_keys)}
        return [(int(ids[row]), str(files[row]), dates[self._night_keys[row]]) for row in rows]

    def _load_exclusions(self):
        """
        Leave out the points the file of excluded points names, if there is one.

        A point is found by its star, image file and night. One that is not
        in the photometry table is kept, to go back in the file when it is
        written, and ``save_status`` says how many there are. If the file
        cannot be read it is left alone from then on, and never written
        over; ``save_status`` says so. The plot is drawn again if any point
        is left out.
        """
        self._exclusions_readable = True
        self._unmatched_exclusions = []
        path = self._exclusions_path
        if path is None or "file" not in self.table.colnames or not path.is_file():
            return
        name = html.escape(path.name)
        try:
            saved = Table.read(path, format="ascii.ecsv")
            # Text that is empty is read back as missing.
            nights = np.ma.filled(saved["night"], "")
            wanted = [
                (int(star), str(file), str(night))
                for star, file, night in zip(saved["star_id"], saved["file"], nights)
            ]
        except Exception as error:
            # astropy raises many kinds of error for a file it cannot make
            # sense of; none of them should stop the light curves being shown.
            self._exclusions_readable = False
            self._show(
                self.save_status,
                f"Could not read {name} ({html.escape(str(error))}), so excluded "
                "points are not being saved. Move or delete that file to save them.",
            )
            return
        row_of = {key: row for row, key in enumerate(self._exclusion_keys(range(len(self.table))))}
        found = {row_of[key] for key in wanted if key in row_of}
        self._unmatched_exclusions = [key for key in wanted if key not in row_of]
        if not wanted:
            return
        said = f"{len(found)} excluded point{'' if len(found) == 1 else 's'} read from {name}"
        unmatched = len(self._unmatched_exclusions)
        if unmatched:
            said += (
                f"; {unmatched} more in that file {'is' if unmatched == 1 else 'are'} "
                "of no image in this photometry file"
            )
        if found:
            self.excluded_rows = found
            self._redraw()
        self._show(self.save_status, said)

    def _write_exclusions(self):
        """
        Write the points left out of the averages to their file.

        Nothing is written when the viewer was given a table rather than a
        file, when the table has no ``file`` column to name the points by, or
        when the file that is there could not be read. A failure to write is
        said in ``save_status``, not raised.
        """
        path = self._exclusions_path
        if path is None or "file" not in self.table.colnames or not self._exclusions_readable:
            return
        keys = self._exclusion_keys(sorted(self.excluded_rows)) + self._unmatched_exclusions
        try:
            Table(rows=keys, names=("star_id", "file", "night"), dtype=(int, str, str)).write(
                path, format="ascii.ecsv", overwrite=True
            )
        except OSError as error:
            self._show(
                self.save_status,
                f"Could not write {html.escape(path.name)}: {html.escape(str(error))}",
            )

    def measurement_row(self, star_id, night):
        """
        The measurement of one star on one night, in the passband on show.

        Parameters
        ----------
        star_id : int
            The star.
        night : int
            The night, as a key (see `night_keys`).

        Returns
        -------
        dict
            A row of the table of saved measurements (see `_saved_row`). The
            averages (see `night_measurement`) are of the images of the star
            that night that have a time, are on the plot (an image with no
            airmass is not on a plot against airmass) and are not in
            ``excluded_rows``, so that they are of the images of the point
            that was clicked.
        """
        ids = np.asarray(self.table["star_id"]).astype(int)
        bjd = _as_float_array(self.table["bjd"])
        x, _ = x_axis_values(self.table, self.x_axis.value)
        in_night = (
            self._passband_rows()
            & (ids == star_id)
            & (self._night_keys == night)
            & np.isfinite(bjd)
            & np.isfinite(x)
        )
        rows = np.flatnonzero(in_night)
        out = np.isin(rows, list(self.excluded_rows))
        used, left_out = rows[~out], rows[out]
        columns = {
            "bjd": float(bjd[used].mean()) if used.size else np.nan,
            **night_measurement(self.table, used),
        }
        return self._saved_row(star_id, night, used, left_out, columns)

    def _saved_row(self, star_id, night, used, left_out, columns):
        """
        A row of a saved table: ``columns`` with what every saved table has.

        Parameters
        ----------
        star_id : int
            The star.
        night : int
            The night, as a key (see `night_keys`).
        used, left_out : numpy.ndarray
            The rows of ``table`` used, and those left out as excluded.
        columns : dict
            The columns of this kind of table, put after the star, its
            position (in degrees; NaN if not known), the passband and the date
            of the night.

        Returns
        -------
        dict
            The row, ending with the number of images used and left out, the
            names of those left out, the photometry file, and who saved it when.
        """
        position = {}
        for name in ("ra", "dec"):
            position[name] = np.nan
            if name in self.table.colnames and used.size:
                value = self.table[name][used[0]]
                if not np.ma.is_masked(value):
                    # One value of a plain table has lost the unit of its column.
                    unit = self.table[name].unit or u.deg
                    position[name] = float(u.Quantity(value, unit).to_value(u.deg))
        excluded_files = ""
        if "file" in self.table.colnames:
            names = np.asarray(self.table["file"]).astype(str)
            excluded_files = FILE_SEPARATOR.join(names[left_out])
        return {
            "star_id": int(star_id),
            "star_name": _marker_names(self.source_list).get(int(star_id), ""),
            **position,
            "passband": str(self.passband.value),
            "night": night_label(night),
            **columns,
            "n_images": int(used.size),
            "n_excluded": int(left_out.size),
            "excluded_files": excluded_files,
            "photometry_file": self._photometry_name,
            "saved_by": user_name(),
            "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _save_row(self, make_row, night, suffix, key, units, description, status):
        """
        Save a row in the file of its night, beside the photometry file.

        The file is named after the photometry file less its ending, then the
        date of the night, then ``suffix``. The date is in the name because
        photometry files tend to all have the same name, one in the folder of
        each night; with it, the tables saved from different nights can be
        put in one folder to be combined without one taking the place of
        another.

        The file is read again each time, so that rows saved from another
        viewer are kept. A row there with the same ``key`` is replaced. If
        the file cannot be read or written it is left as it is.

        Parameters
        ----------
        make_row : callable
            Gives the row (see `_saved_row`). It is called only when there
            is a file to save in, and what it raises is said, not raised.
        night : int
            The night, as a key (see `night_keys`).
        suffix : str
            The end of the name of the file.
        key : tuple of str
            The columns that say which row this one replaces; the rows are
            sorted by them.
        units : dict
            Units of the columns that have one.
        description : str
            What the ``bjd`` column is.
        status : `ipywidgets.HTML`
            Where to say what was saved, or why it was not.
        """
        if self._image_folder is None:
            self._show(status, "Not saved: the viewer was given a table, not a file")
            return
        stem = Path(self._photometry_name).stem
        path = self._image_folder / f"{stem}-{night_label(night)}{suffix}"
        name = html.escape(path.name)
        replaced = False
        try:
            saved = Table(rows=[make_row()], units=units, descriptions={"bjd": description})
            if path.is_file():
                old = Table.read(path, format="ascii.ecsv")
                # Text that is empty is read back as missing.
                same = np.logical_and.reduce(
                    [np.ma.filled(old[column], "") == saved[column][0] for column in key]
                )
                replaced = bool(same.any())
                saved = vstack([old[~same], saved])
                saved.sort(list(key))
            saved.write(path, format="ascii.ecsv", overwrite=True)
        except Exception as error:
            # astropy raises many kinds of error for a table or a file it
            # cannot make sense of, and a disk can fail in as many ways.
            self._show(status, f"Not saved in {name}: {html.escape(str(error))}")
            return
        self._show(status, f"Saved in {name}" + (", in place of the earlier one" if replaced else ""))

    def _save_measurement(self):
        """
        Save the average of the night whose point is selected.

        It goes in the file of that night ending in `MEASUREMENTS_SUFFIX`
        (see `_save_row`), in place of a row there of the same star and
        passband.
        """
        if self._selected_night is None:
            return
        star_id, night = self._selected_night
        self._save_row(
            lambda: self.measurement_row(star_id, night),
            night,
            MEASUREMENTS_SUFFIX,
            ("star_id", "passband"),
            MEASUREMENT_UNITS,
            BJD_DESCRIPTION,
            self.save_status,
        )

    def _save_time(self):
        """
        Save the fitted time, with the label typed beside the button.

        It goes in the file of the night ending in `FITTED_TIMES_SUFFIX`
        (see `_save_row`), in place of a row there of the same star,
        passband, kind (maximum or minimum) and label. The fitted value is
        saved as it is in ``fit_result``, with the name of its quantity.
        """
        fit = self.fit_result
        columns = {"kind": fit["kind"], "label": self.time_label.value.strip()} | {
            name: fit[name] for name in ("bjd", "bjd_error", "quantity", "value", "start", "end", "degree")
        }
        self._save_row(
            lambda: self._saved_row(fit["star_id"], fit["night"], fit["rows"], fit["excluded_rows"], columns),
            fit["night"],
            FITTED_TIMES_SUFFIX,
            ("star_id", "passband", "kind", "label"),
            TIME_UNITS,
            TIME_DESCRIPTION,
            self.time_status,
        )

    def _error_bars(self, x, y, err, color, opacity=1.0):
        """
        A vertical bar of plus and minus one error on each point.

        A point with no error is still plotted, just without a bar.
        """
        has_error = np.isfinite(err)
        x, y, err = x[has_error], y[has_error], err[has_error]
        return Lines(
            x=np.column_stack([x, x]),
            y=np.column_stack([y - err, y + err]),
            scales={"x": self.x_scale, "y": self.y_scale},
            colors=[color],
            opacities=[opacity],
            display_legend=False,
        )

    def fit_axes(self):
        """
        Fit both axes to the marks on the figure, with a little room around them.

        This is what the "Reset view" button does, and what happens after
        every redraw, so a zoomed plot always comes back to the points that
        are plotted now.
        """
        # What the fit of a time draws is not data to fit the axes to.
        marks = [m for m in self.figure.marks if m not in self._fit_marks]
        # The two ends of the x range are set one after the other; the ticks
        # wait for both.
        with self.x_scale.hold_trait_notifications():
            self._set_range(self.x_scale, [m.x for m in marks])
        self._set_range(self.y_scale, [m.y for m in marks])
        # Even if the range is as it was, the choice of x axis may not be.
        self._update_time_ticks()

    def _update_time_ticks(self):
        """
        Choose the ticks of the BJD axis and of the UTC axis above the plot.

        They are for the range the x axis has now. The BJD axis gets ticks at
        round numbers, written out in full with at least `BJD_MIN_DECIMALS`
        decimal places: left to itself, bqplot spaces ticks evenly between
        the ends of the axis and writes a number this long with an exponent.
        The UTC axis gets ticks at round UTC times; it is not drawn unless
        the x axis is BJD, or if there is nothing to put a tick on.
        """
        low, high = self.x_scale.min, self.x_scale.max
        is_bjd = self.x_axis.value == "BJD" and None not in (low, high) and low < high
        bjd_ticks, bjd_format = None, None
        ticks, labels, title = np.array([]), [], ""
        if is_bjd:
            bjd_ticks, decimals = round_ticks(low, high, BJD_MAX_TICKS)
            bjd_format = f".{max(decimals, BJD_MIN_DECIMALS)}f"
            ticks, labels, title = utc_ticks(low + BJD_OFFSET, high + BJD_OFFSET)
            ticks = ticks - BJD_OFFSET
        with self._bottom_axis.hold_sync():
            # With neither set, the axis goes back to bqplot's own ticks.
            self._bottom_axis.tick_values = bjd_ticks
            self._bottom_axis.tick_format = bjd_format
        show = len(labels) > 0
        # All in one message, with the tick values last (see
        # `_TickValuesLastAxis`), so the browser never draws new ticks with
        # the labels of the old ones.
        with self.utc_axis.hold_sync():
            self.utc_axis.tick_values = ticks
            self.utc_axis.tick_labels = {
                _tick_label_key(tick): label for tick, label in zip(ticks, labels)
            }
            self.utc_axis.label = title
            self.utc_axis.visible = show
        top = PLOT_MARGIN_TOP_WITH_UTC if show else PLOT_MARGIN["top"]
        self.figure.fig_margin = dict(PLOT_MARGIN, top=top)

    @staticmethod
    def _set_range(scale, arrays):
        """
        Fit ``scale`` to the plotted data in ``arrays``.

        Setting the limits explicitly, rather than leaving the scale to fit
        itself, makes sure each axis follows the current selection instead
        of hanging on to the range of whatever was plotted before.
        """
        values = np.concatenate([np.ravel(v) for v in arrays] or [[]])
        values = values[np.isfinite(values)]
        if values.size == 0:
            scale.min = None
            scale.max = None
            return
        low, high = values.min(), values.max()
        pad = (high - low) * AXIS_PADDING or 0.05
        scale.min = float(low - pad)
        scale.max = float(high + pad)

    def _install_marks(self, marks):
        """Put ``marks`` on the figure and close the marks they replace.

        Assigning ``figure.marks`` only detaches the old marks; ipywidgets
        keeps them (and their data arrays) registered until they are closed.
        What the fit of a time drew goes with them, so it is drawn again.
        """
        old = list(self.figure.marks)
        self.figure.marks = marks
        for mark in old:
            mark.close()
        self._fit()
