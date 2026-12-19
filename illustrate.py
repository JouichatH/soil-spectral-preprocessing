"""Animate measured spectra in the style of the Geoderma figures."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from PIL import Image

from example import spectra
from preprocessing import PAPER, RECIPES, align, continuum, transform, trend

# Figure 3 skips pink in Matplotlib's tab10 cycle.
COLORS = dict(zip(PAPER, ("C0", "C1", "C2", "C3", "C4", "C5", "C7", "C8", "C9")))
SERIF = "serif"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#b0b0b0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "lines.linewidth": 2,
    "path.simplify": False,
    "pdf.fonttype": 42,
}
WAVENUMBER = r"Wavenumber $cm^{-1}$"


def figure(width, height, rows, cols=1):
    fig = Figure(figsize=(width, height), dpi=108)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, sharex=True)


def label(ax, title, ylabel):
    ax.set_title(title, pad=6)
    ax.set_ylabel(ylabel, family=SERIF, fontsize=15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))


def positions(x, n=81):
    """Sweep left to right even when the MIR axis is descending."""
    return np.rint(np.linspace(len(x) - 1, 0, n)).astype(int)


def follow(fig, x, traces, indices, extra=None):
    """Draw a common cursor. Each trace is an axis and its measured or derived line."""
    guides = [
        ax.axvline(x[0], color="0.28", lw=0.9, ls=":", zorder=5)
        for ax in dict.fromkeys(ax for ax, _ in traces)
    ]
    markers = [
        ax.plot([], [], "o", ms=6, mfc="white", mec=line.get_color(), mew=1.7, zorder=8)[0]
        for ax, line in traces
    ]
    for i in indices:
        for guide in guides:
            guide.set_xdata([x[i], x[i]])
        for marker, (_, line) in zip(markers, traces):
            marker.set_data([x[i]], [line.get_ydata()[i]])
        overlay = extra(i) if extra else []
        yield fig, [*overlay, *guides, *markers]


def atlas(scans, *, single=False):
    """Compute percentiles after processing each scan, separately at every wavenumber."""
    x = scans.columns.to_numpy()
    fig, axes = figure(16, 9.6, 3, 3)
    fig.subplots_adjust(left=0.078, right=0.983, bottom=0.085, top=0.955, wspace=0.36, hspace=0.39)
    traces = []
    for ax, name in zip(axes.flat, PAPER):
        color = COLORS[name]
        values = transform(scans, x, name)
        if single:
            y = values[0]
        else:
            lo, q1, y, q3, hi = np.percentile(values, [5, 25, 50, 75, 95], axis=0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.2)
            ax.fill_between(x, q1, q3, color=color, alpha=0.3)
        (line,) = ax.plot(x, y, color=color)
        traces.append((ax, line))
        if name == "Raw":
            label(ax, "Raw spectrum" if single else "Raw spectra", "Absorbance")
        else:
            label(ax, name, "Transformed Absorbance")
    for ax in axes[-1]:
        ax.set_xlabel(WAVENUMBER)
        ax.set_xticks(np.arange(500, 4001, 500))
        ax.tick_params(axis="x", labelsize=11)
    axes[0, 0].set_xlim(4100, 475)
    yield from follow(fig, x, traces, positions(x))


def pair(x, top, bottom, *, wavelength=False, legend=False):
    fig, (a, b) = figure(10, 6.1, 2)
    fig.subplots_adjust(
        left=0.134, right=0.969, top=0.855 if legend else 0.93, bottom=0.116, hspace=0.33
    )
    label(a, *top)
    label(b, *bottom)
    b.set_xlabel("Wavelength (nm)" if wavelength else WAVENUMBER)
    if wavelength:
        b.set_xlim(350, 2550)
        b.set_xticks(np.arange(400, 2501, 300))
    elif x.size > 500:
        b.set_xticks(np.arange(500, 4001, 500))
        b.set_xlim(4100, 475)
    else:
        b.set_xlim(x[-1] + 2, x[0] - 2)
    return fig, a, b


def alignment(scans):
    section = scans.loc[:, 3660:3720]
    original, raw = section.columns.to_numpy(), section.iloc[0].to_numpy()
    x = np.arange(3660, 3721, 1.5)
    y = align(original, [raw], x)[0]
    fig, a, b = pair(
        x,
        (r"Original grid (2 $cm^{-1}$)", "Absorbance"),
        (r"Linear interpolation (1.5 $cm^{-1}$)", "Absorbance"),
    )
    a.plot(original, raw, "o-", ms=4, lw=1.3)
    (line,) = b.plot(x, y, "o-", ms=4, lw=1.3, color="C1")
    (segment,) = a.plot([], [], "o-", ms=7, color="C1")
    (point,) = a.plot([], [], "o", mfc="white", mec="C1", mew=1.7, ms=6, zorder=8)
    guide = a.axvline(x[0], color="0.28", lw=0.9, ls=":")

    def bracket(i):
        j = max(1, np.searchsorted(original, x[i]))
        segment.set_data(original[j - 1 : j + 1], raw[j - 1 : j + 1])
        point.set_data([x[i]], [y[i]])
        guide.set_xdata([x[i], x[i]])
        return [segment, guide, point]

    yield from follow(fig, x, [(b, line)], positions(x, len(x)), bracket)


def savitzky_golay(scans, order):
    grid = scans.columns.to_numpy()
    name = f"SG{order}"
    zoom = (grid >= 3540) & (grid <= 3760)
    x = grid[zoom]
    raw = scans.iloc[0].to_numpy()[zoom]
    y = transform(scans.iloc[:1], grid, name)[0, zoom]
    ylabel = ["Absorbance", r"$dA/d\tilde{\nu}$ (cm)", r"$d^2A/d\tilde{\nu}^2$ (cm²)"][order]
    fig, a, b = pair(x, ("Raw spectrum", "Absorbance"), (name, ylabel))
    b.set_xticks(np.arange(3540, 3761, 20))
    a.plot(x, raw, color="C0")
    (line,) = b.plot(x, y, color=COLORS[name])
    window = Rectangle(
        (x[0], 0), 20, 1, transform=a.get_xaxis_transform(), color=COLORS[name], alpha=0.13, lw=0
    )
    a.add_patch(window)
    (samples,) = a.plot([], [], "o", ms=4, color="C0", zorder=5)
    (fit,) = a.plot([], [], color="black", lw=1.6, zorder=6)
    (center,) = a.plot([], [], "o", mfc="white", mec="black", ms=6, zorder=7)

    def move(i):
        w, v = x[i - 5 : i + 6], raw[i - 5 : i + 6]
        poly = np.polynomial.Polynomial.fit(w, v, 2)
        u = np.linspace(w[0], w[-1], 60)
        window.set_x(w[0])
        samples.set_data(w, v)
        fit.set_data(u, poly(u))
        center.set_data([x[i]], [poly(x[i])])
        return [window, samples, fit, center]

    yield from follow(fig, x, [(b, line)], positions(x[5:-5], 101) + 5, move)


def correction(scans, name):
    x, raw = scans.columns.to_numpy(), scans.iloc[:3]
    fig, a, b = pair(
        x, ("Raw spectra", "Absorbance"), (name, "Transformed Absorbance"), legend=True
    )
    reference = scans.iloc[3:19].mean().to_numpy()
    corrected = transform(raw, x, name, reference=reference)
    traces = []
    for j, (sample, row) in enumerate(raw.iterrows()):
        (first,) = a.plot(x, row, lw=1.6, label=sample, color=f"C{j}")
        (second,) = b.plot(x, corrected[j], lw=1.6, color=f"C{j}")
        traces.extend([(a, first), (b, second)])
    if name == "MSC":
        a.plot(x, reference, "k--", lw=1.4, label="Reference")
    fig.legend(loc="upper center", frameon=False, ncol=4, prop={"family": SERIF, "size": 13})
    yield from follow(fig, x, traces, positions(x))


def processing_step(scans, before, after):
    x = scans.columns.to_numpy()
    row = scans.iloc[:1]
    baseline = None
    if after == "CR":
        original = row.to_numpy()[0]
        baseline = continuum(x, original)
        result = original / baseline
        fig, a, b = pair(
            x,
            ("VisNIR spectrum", "Reflectance"),
            ("Continuum removal", "Relative reflectance"),
            wavelength=True,
        )
        b.set_yticks(np.arange(0.75, 1.01, 0.05))
    else:
        original, result = (transform(row, x, key)[0] for key in (before, after))
        top = {"Raw": ("Raw spectrum", "Absorbance"), "SG0": ("SG0", "Absorbance")}.get(
            before, (before, "Transformed Absorbance")
        )
        ylabel = "Absorbance" if after == "SG0" else "Transformed Absorbance"
        fig, a, b = pair(x, top, (after, ylabel))
        if after.endswith("-DT"):
            baseline = trend(x, original[None, :])[0]
        elif after.endswith("-SNV"):
            baseline = np.full_like(original, original.mean())
    (first,) = a.plot(x, original, color=COLORS[before])
    (second,) = b.plot(x, result, color=COLORS.get(after, "C1"))
    if baseline is not None:
        a.plot(x, baseline, "k--", lw=1.45)
    (drop,) = a.plot([], [], color="0.18", lw=1.7)

    def difference(i):
        if baseline is not None:
            drop.set_data([x[i], x[i]], [original[i], baseline[i]])
        return [drop]

    steps = positions(x, 81 if after in ("CR", "SNV-DT") else 45)
    if after == "CR":
        steps = steps[::-1]
    yield from follow(fig, x, [(a, first), (b, second)], steps, difference)


def sequence(scans):
    steps = ["Raw", "SG0", "SG0-SNV", "SG0-SNV-DT"]
    for start, end in zip(steps, steps[1:]):
        yield from processing_step(scans, start, end)


def ranking(scores):
    """Pool the equally sized validation folds in the bundled example."""
    errors = scores.filter(regex=r"^fold_").to_numpy()
    pooled = np.sqrt(np.cumsum(errors**2, axis=1) / np.arange(1, 6))
    np.testing.assert_allclose(pooled[:, -1], scores.cv_rmse)
    models = ["PLS-2", "PLS-5", "PLS-10", "Cubist"]
    for fold in range(1, 6):
        fig = Figure(figsize=(13, 8.6), dpi=108)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2)
        fig.subplots_adjust(
            left=0.119, right=0.98, top=0.904, bottom=0.08, hspace=0.36, wspace=0.37
        )
        fig.suptitle(
            f"Validation folds 1–{fold}" if fold > 1 else "Validation fold 1",
            family=SERIF,
            fontsize=15,
            y=0.989,
        )
        for j, (ax, name) in enumerate(zip(axes.flat, models)):
            rows = scores.model == name
            values = pd.Series(pooled[rows, fold - 1], index=scores.recipe[rows]).loc[list(RECIPES)]
            xmax = pooled[rows].max() * 1.21
            ax.set_xlim(0, xmax)
            ax.set_ylim(len(values) - 0.4, -0.6)
            ax.grid(False)
            ax.grid(axis="y", color="0.82", ls=":", lw=0.6)
            ax.set_yticks(range(len(values)), values.index, family=SERIF, fontsize=13)
            ax.tick_params(axis="y", length=0, pad=7)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_title(f"{'abcd'[j]}.   {name}", family=SERIF, fontsize=15)
            ax.set_xlabel("RMSE (pH units)", family=SERIF, fontsize=14)
            for k, value in enumerate(values):
                color = "#ff0051" if k == values.argmin() else "C0"
                ax.barh(k, value, height=0.58, color=color)
                ax.text(
                    value + 0.012 * xmax, k, f"{value:.4f}", va="center", family=SERIF, fontsize=12
                )
        yield fig, []


def save(name, frames, directory=Path("assets")):
    # Share a palette across all frames to avoid flickering edges on the lines and type.
    palette = Image.new("P", (1, 1))
    hues = ["black", *mpl.colormaps["tab10"].colors, "#ff0051"]
    colors = [np.linspace(mpl.colors.to_rgb(c), (1, 1, 1), 20) for c in hues]
    colors = np.vstack(colors)
    colors[colors.min(axis=1) > 0.94] = 1  # Keep the paper background pure white.
    palette.putpalette(np.round(255 * colors).astype("uint8").tobytes())
    images, durations = [], []
    previous = None
    for fig, moving in frames:
        if previous is not fig:
            if previous is not None:
                durations[-1] = 1500
            # Cache the plots and redraw only the window, markers and cursor.
            for artist in moving:
                artist.set_animated(True)
            fig.canvas.draw()
            background = fig.canvas.copy_from_bbox(fig.bbox)
        fig.canvas.restore_region(background)
        for artist in moving:
            fig.draw_artist(artist)
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        images.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
        durations.append(90 if previous is fig else 450)
        previous = fig
    durations[-1] = 3200 if name == "search" else 1350
    images[0].save(
        directory / f"{name}.gif",
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=durations,
        optimize=True,
    )
    print(name, flush=True)


def figures():
    scans = spectra()
    yield "atlas", atlas(scans)
    yield "sample", atlas(scans, single=True)
    yield "alignment", alignment(scans)
    for order in range(3):
        yield f"sg{order}", savitzky_golay(scans, order)
    yield "snv", correction(scans, "SNV")
    yield "dt", processing_step(scans, "SNV", "SNV-DT")
    yield "sequence", sequence(scans)
    yield "msc", correction(scans, "MSC")
    yield "cr", processing_step(spectra("visnir"), "Raw", "CR")
    yield "search", ranking(pd.read_csv("out/development.csv"))


if __name__ == "__main__":
    Path("assets").mkdir(exist_ok=True)
    with mpl.rc_context(STYLE):
        for name, frames in figures():
            save(name, frames)
