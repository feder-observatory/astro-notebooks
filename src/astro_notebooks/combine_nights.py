"""Put what the light curve viewer saved for each night of an object in one file."""

from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time

from astro_notebooks.lightcurve_viewer import (
    EXCLUSIONS_SUFFIX,
    FITTED_TIMES_SUFFIX,
    MEASUREMENTS_SUFFIX,
    _as_float_array,
)

# Column of the status table that counts the rows of each kind of saved file.
SAVED_COUNTS = {MEASUREMENTS_SUFFIX: "measurements", FITTED_TIMES_SUFFIX: "fitted_times"}

# The combined tables are sorted by these columns, which both kinds have.
SORT_COLUMNS = ["star_id", "passband", "bjd"]

# Color and marker of each passband on the plot of the combined measurements.
# A passband keeps its own whichever others are plotted; any other passband
# takes the next of the spare ones.
PASSBAND_STYLES = {"B": ("#257de0", "o"), "V": ("#008a17", "s"), "SR": ("#ec4647", "D"), "SI": ("#6a4ce2", "^")}
SPARE_STYLES = (("#f47230", "v"), ("#00b894", "P"), ("#f2a600", "X"), ("#ee7fac", "*"))


def combine_nights(folder="."):
    """
    Combine the tables saved in the night folders of the folder of an object.

    Each folder inside ``folder`` is taken to be a night. Every table the
    light curve viewer saved in one (the measurements of the night, and the
    fitted times of maximum or minimum) is read, and all the rows of each
    kind are written to one file in ``folder``, named after that folder: for
    the folder ``ngc-7331``, ``ngc-7331-night-measurements.ecsv`` and
    ``ngc-7331-fitted-times.ecsv``. A file that is there already is written
    over, but is left as it is if nothing of its kind is saved any more. The
    rows are sorted by star, passband and time, and each has the
    name of the night folder it came from in a column ``folder``. A night
    measured from two photometry files has a row from each; the column
    ``photometry_file`` tells them apart.

    The combined measurements can be opened in the light curve viewer like a
    photometry file, each night being one point. For that, two columns are
    not as they were saved: ``night`` is the whole number stellarphot writes
    (the MJD of noon before the night) with the date as text in
    ``night_date``, and the error of the instrumental magnitude is called
    ``mag_error``, not ``mag_inst_error``. The fitted times have the same
    two night columns.

    Parameters
    ----------
    folder : str or `pathlib.Path`, optional
        The folder of the object. The default is the current folder.

    Returns
    -------
    status : `astropy.table.Table`
        One row for each night folder: its name, how many image files it has
        (names with ``.fit`` in them), the names of its photometry files
        (``photometry*.ecsv``), how many measurements and fitted times were
        saved there, the passbands of the measurements, and what it still
        needs: ``"photometry"`` if it has nothing saved and no photometry
        file, ``"a saved measurement or time"`` if it has a photometry file
        but nothing saved. A saved file that could not be read, that has no
        star, passband or time column, or that has a column of another type
        than the nights before it, is named there too, and is left out of the
        combined file.
    written : list of `pathlib.Path`
        The combined files that were written; none if nothing was saved.
    """
    folder = Path(folder).resolve()
    tables = {suffix: [] for suffix in SAVED_COUNTS}
    status = []
    for night in sorted(path for path in folder.iterdir() if path.is_dir() and not path.name.startswith(".")):
        counts = dict.fromkeys(SAVED_COUNTS, 0)
        passbands, unread = set(), []
        for suffix in SAVED_COUNTS:
            for path in sorted(night.glob("*" + suffix)):
                try:
                    table = Table.read(path, format="ascii.ecsv")
                    table["folder"] = night.name
                    # The night and the error of the instrumental magnitude as
                    # in a photometry file, so that the viewer can plot these.
                    table.rename_column("night", "night_date")
                    table["night"] = Time(list(table["night_date"]), scale="utc").mjd.astype(int)
                    if "mag_inst_error" in table.colnames:
                        table.rename_column("mag_inst_error", "mag_error")
                    # These raise for a table with no star, passband or time,
                    # or with a column of another type than the nights before.
                    # A column only some nights have is blank for the others.
                    table.sort(SORT_COLUMNS)
                    stacked = vstack([*tables[suffix], table])
                except Exception:
                    # astropy raises many kinds of error for a file it cannot make sense of.
                    unread.append(path.name)
                    continue
                tables[suffix] = [stacked]
                counts[suffix] += len(table)
                if suffix == MEASUREMENTS_SUFFIX:
                    passbands.update(str(passband) for passband in table["passband"])
        photometry = [
            path.name
            for path in sorted(night.glob("photometry*.ecsv"))
            if not path.name.endswith((*SAVED_COUNTS, EXCLUSIONS_SUFFIX))
        ]
        needs = []
        if not any(counts.values()):
            needs.append("a saved measurement or time" if photometry else "photometry")
        if unread:
            needs.append("could not read " + ", ".join(unread))
        status.append(
            (
                night.name,
                len(list(night.glob("*.fit*"))),
                ", ".join(photometry),
                *counts.values(),
                " ".join(sorted(passbands)),
                "; ".join(needs),
            )
        )
    written = []
    for suffix, saved in tables.items():
        if saved:
            saved[0].sort(SORT_COLUMNS)
            written.append(folder / (folder.name + suffix))
            saved[0].write(written[-1], format="ascii.ecsv", overwrite=True)
    names = ("folder", "images", "photometry_files", *SAVED_COUNTS.values(), "passbands", "still_needs")
    return Table(rows=status or None, names=names), written


def plot_measurements(measurements, separate_passbands=False):
    """
    Plot the calibrated magnitudes of the combined measurements against date.

    Parameters
    ----------
    measurements : `astropy.table.Table`
        The combined measurements `combine_nights` wrote.
    separate_passbands : bool, optional
        If True, each passband has a panel of its own, one above the other,
        all spanning the same magnitudes. The default is every passband in
        one panel.

    Returns
    -------
    `matplotlib.figure.Figure`
        The plot, brighter at the top, with the measurements of a passband
        joined by a line in order of time and the passbands in different
        colors and markers. Each star has its own panel, or its own column
        of panels, and every panel spans the same dates, which are those of
        the ``bjd`` column as they are: barycentric, in TDB. Measurements
        with no calibrated magnitude or no time are left out.

    Raises
    ------
    ValueError
        If no measurement has a calibrated magnitude and a time.
    """
    # A missing number is NaN here, whether it was NaN or blank in the file.
    columns = {name: _as_float_array(measurements[name]) for name in ("bjd", "mag_cal", "mag_cal_error")}
    columns |= {name: np.asarray(measurements[name]) for name in ("star_id", "passband")}
    calibrated = np.isfinite(columns["mag_cal"]) & np.isfinite(columns["bjd"])
    if not calibrated.any():
        raise ValueError("No saved measurement has a calibrated magnitude, so there is nothing to plot")
    spare = cycle(SPARE_STYLES)
    # The known passbands first, from blue to red, then any others.
    found = set(columns["passband"][calibrated])
    passbands = [band for band in PASSBAND_STYLES if band in found] + sorted(found - set(PASSBAND_STYLES))
    styles = {band: PASSBAND_STYLES.get(band) or next(spare) for band in passbands}
    stars = np.unique(columns["star_id"][calibrated])
    # Each row of panels has these passbands; each column is a star.
    in_row = [[band] for band in passbands] if separate_passbands else [passbands]
    figure, axes = plt.subplots(
        len(in_row),
        len(stars),
        sharex=True,
        sharey="col",
        squeeze=False,
        figsize=(8 * len(stars), 1 + 2.5 * len(in_row)),
        layout="constrained",
    )
    for row, bands in zip(axes, in_row):
        for axis, star in zip(row, stars):
            for band in bands:
                rows = np.flatnonzero(calibrated & (columns["star_id"] == star) & (columns["passband"] == band))
                rows = rows[np.argsort(columns["bjd"][rows])]
                if rows.size:
                    axis.errorbar(
                        Time(columns["bjd"][rows], format="jd", scale="tdb").to_datetime(),
                        columns["mag_cal"][rows],
                        yerr=columns["mag_cal_error"][rows],
                        marker=styles[band][1],
                        color=styles[band][0],
                        linewidth=1,
                        markersize=8,
                        # Open markers: passbands of nearly the same magnitude
                        # sit on top of each other, and each still shows.
                        markerfacecolor="none",
                        markeredgewidth=1.5,
                        label=band,
                    )
            axis.yaxis.set_inverted(True)
            axis.set_ylabel(f"{bands[0]} magnitude" if separate_passbands else "Calibrated magnitude")
            axis.grid(alpha=0.3)
            if not separate_passbands:
                # Outside the panel, where it cannot cover a point.
                axis.legend(title="Passband", loc="upper left", bbox_to_anchor=(1.01, 1))
    for axis, star in zip(axes[0], stars):
        axis.set_title(f"Star {star}")
    for axis in axes[-1]:
        axis.set_xlabel("Date (barycentric, TDB)")
        axis.tick_params(axis="x", labelrotation=30)
    return figure
