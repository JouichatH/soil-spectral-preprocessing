"""Render the teaching figures with Pillow and Matplotlib's bundled fonts."""

from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from example import spectra
from preprocessing import PAPER, RECIPES, align, continuum, snv, transform, trend

INK, PANEL, RULE = "#0b1928", "#122638", "#335066"
WHITE, MUTED = "#f3f6fa", "#a8bfce"
AQUA, GOLD, IRIS, CORAL = "#50e0c3", "#ffd181", "#b2aeff", "#ff907b"
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
ASSETS = Path("assets")
ASSETS.mkdir(exist_ok=True)


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        str(FONTS / ("DejaVuSans" + ("-Bold" if bold else "") + ".ttf")), size * 2
    )


def text(d, x, y, label, size=18, color=WHITE, bold=False, anchor="lm"):
    d.text((2 * x, 2 * y), str(label), color, font(size, bold), anchor=anchor)


def line(d, points, color, width=1):
    d.line(
        [(round(2 * x), round(2 * y)) for x, y in points],
        fill=color,
        width=2 * width,
        joint="curve",
    )


def dot(d, x, y, color, radius=5):
    d.ellipse(((x - radius) * 2, (y - radius) * 2, (x + radius) * 2, (y + radius) * 2), fill=color)


def page(title, tag, height=600):
    image = Image.new("RGB", (2160, height * 2), INK)
    d = ImageDraw.Draw(image)
    text(d, 36, 39, title, 29, WHITE, True)
    text(d, 1044, 40, tag, 20, GOLD, True, "rm")
    line(d, [(36, 78), (1044, 78)], RULE)
    return image, d


def save(name, render, frames=65):
    images = []
    for t in np.linspace(0, 1, frames):
        image = render(t)
        images.append(image.resize((1080, image.height // 2), Image.Resampling.LANCZOS))
    # Share one palette so static labels stay still between frames.
    strip = Image.new("RGB", (1080, images[0].height * 3))
    for i, frame in enumerate([images[0], images[frames // 2], images[-1]]):
        strip.paste(frame, (0, i * frame.height))
    palette = strip.quantize(192)
    frames8 = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    frames8[0].save(
        ASSETS / f"{name}.gif",
        save_all=True,
        append_images=frames8[1:],
        loop=0,
        duration=[500] + [90] * (frames - 2) + [1750],
        optimize=False,
    )
    print(name, flush=True)


def scale(values, top, bottom):
    lo, hi = np.min(values), np.max(values)
    pad = max((hi - lo) * 0.08, 1e-10)
    return lambda v: bottom - (np.asarray(v) - lo + pad) / (hi - lo + 2 * pad) * (bottom - top)


def atlas(t):
    grid = scans.columns.to_numpy()
    row = scans.iloc[[0]].to_numpy()
    i = round((1 - t) * (len(grid) - 1))
    im, d = page("One MIR scan, nine views", f"{grid[i]:,} cm⁻¹", 744)
    for j, name in enumerate(PAPER):
        left, top = 34 + j % 3 * 342, 100 + j // 3 * 197
        d.rounded_rectangle((2 * left, 2 * top, 2 * (left + 328), 2 * (top + 182)), 18, PANEL)
        text(d, left + 16, top + 25, name.replace("-", " → "), 19, WHITE, True)
        y = transform(row, grid, name)[0]
        xx = np.linspace(left + 312, left + 16, len(y))
        yy = scale(y, top + 45, top + 168)(y)
        line(d, [(xx[i], top + 46), (xx[i], top + 168)], "#66879d")
        line(d, zip(xx, yy), [GOLD, AQUA, IRIS, CORAL, AQUA, AQUA, IRIS, IRIS, CORAL][j], 2)
        dot(d, xx[i], yy[i], WHITE)
    text(d, 36, 712, "ICRAF–ISRIC   ·   FS21_FS509   ·   3,950 → 650 cm⁻¹", 18, MUTED)
    text(d, 1044, 712, "Independent vertical scales", 17, MUTED, anchor="rm")
    return im


def ticks(d, grid, increasing):
    for i in np.linspace(0, len(grid) - 1, 6).round().astype(int):
        x = 100 + 874 * i / (len(grid) - 1)
        value = grid[i if increasing else -1 - i]
        text(d, x, 542, f"{value:.0f}", 16, MUTED, anchor="mm")
    title = "Wavelength (nm)" if increasing else "Wavenumber (cm⁻¹)"
    text(d, 537, 578, title, 17, MUTED, anchor="mm")


def panel(d, grid, values, top, title, i, color, *, reveal=False, extra=None, increasing=False):
    series = np.atleast_2d(values)
    y = scale(series if extra is None else np.vstack((series, extra)), top + 38, top + 189)
    x = np.linspace(100, 974, len(grid))
    if not increasing:
        x = x[::-1]
    text(d, 38, top + 8, title, 19, color, True)
    for v in [series.min(), series.max()]:
        line(d, [(100, y(v)), (974, y(v))], RULE)
        text(d, 92, y(v), f"{v:.2g}", 15, MUTED, anchor="rm")
    if series.min() < 0 < series.max():
        line(d, [(100, y(0)), (974, y(0))], "#57778d")
    line(d, [(x[i], top + 31), (x[i], top + 195)], "#819aaf")
    for j, z in enumerate(series):
        hue = [AQUA, IRIS, CORAL, GOLD][j] if len(series) > 1 else color
        part = slice(None, i + 1) if increasing else slice(i, None)
        if reveal:
            line(d, zip(x, y(z)), "#375167", 2)
        else:
            part = slice(None)
        line(d, zip(x[part], y(z[part])), hue, 3 if len(series) == 1 else 2)
        dot(d, x[i], y(z[i]), hue, 5)
    return x, y


def filter_frame(t, order):
    grid = scans.columns.to_numpy()
    raw = scans.iloc[0].to_numpy()
    result = transform([raw], grid, f"SG{order}")[0]
    zoom = (grid >= 3540) & (grid <= 3760)
    grid, raw, result = grid[zoom], raw[zoom], result[zoom]
    i = round((1 - t) * (len(grid) - 11)) + 5
    operation = ["Smoothing", "First derivative", "Second derivative"][order]
    im, d = page(f"SG{order}   /   {operation}", f"{grid[i]:,} cm⁻¹")
    x, y = panel(d, grid, raw, 108, "Absorbance", i, MUTED)
    span = slice(i - 5, i + 6)
    w = grid[span]
    fit = np.polynomial.Polynomial.fit(w, raw[span], 2)
    text(d, 1043, 116, "11 samples   ·   quadratic fit", 17, GOLD, anchor="rm")
    d.rectangle((2 * x[i + 5], 276, 2 * x[i - 5], 610), fill="#2b3e47")
    for u, v in zip(x[span], y(raw[span])):
        dot(d, u, v, WHITE, 3)
    xx = np.linspace(x[i + 5], x[i - 5], 40)
    line(d, zip(xx, y(fit(np.linspace(w[-1], w[0], 40)))), GOLD, 3)
    dot(d, x[i], y(fit(grid[i])), GOLD)
    title = ["Smoothed absorbance", "Slope per cm⁻¹", "Curvature per (cm⁻¹)²"][order]
    panel(d, grid, result, 330, title, i, AQUA, reveal=True)
    text(d, 1043, 338, f"{result[i]:+.3g}", 18, AQUA, True, "rm")
    ticks(d, grid, False)
    return im


def correction(t, recipe):
    grid = scans.columns.to_numpy()
    ref = scans.iloc[3:19].mean().to_numpy()
    y = scans.iloc[:3].to_numpy()
    overlay = None
    if recipe == "SNV":
        title, above, below = (
            "SNV   /   Standard normal variate",
            "Absorbance",
            "Centered and scaled within each scan",
        )
        corrected = snv(y)
    elif recipe == "MSC":
        title, above, below = (
            "MSC   /   Scatter correction",
            "Absorbance",
            "Aligned to the training mean",
        )
        corrected = transform(y, grid, "MSC", reference=ref)
        overlay = ref
    elif recipe == "DT":
        title, above, below = (
            "DT   /   Quadratic detrending",
            "After SNV",
            "Residual after subtracting the fitted baseline",
        )
        y = snv(scans.iloc[[0]].to_numpy())
        overlay = trend(grid, y)[0]
        corrected = y - overlay
    elif recipe == "CR":
        title, above, below = (
            "Continuum removal",
            "Reflectance",
            "Reflectance divided by its upper envelope",
        )
        grid = visnir.columns.to_numpy()
        y = visnir.iloc[0].to_numpy()
        overlay = continuum(grid, y)
        corrected = y / overlay
    increasing = recipe == "CR"
    i = round((t if increasing else 1 - t) * (len(grid) - 1))
    im, d = page(title, f"{grid[i]:,} " + ("nm" if increasing else "cm⁻¹"))
    x, sy = panel(d, grid, y, 108, above, i, MUTED, extra=overlay, increasing=increasing)
    if overlay is not None:
        label = {"MSC": "Training mean", "DT": "Quadratic fit", "CR": "Upper envelope"}[recipe]
        text(d, 1042, 116, label, 17, GOLD, True, "rm")
        line(d, zip(x, sy(overlay)), GOLD, 2)
        dot(d, x[i], sy(overlay[i]), GOLD)
        if recipe != "MSC":
            line(d, [(x[i], sy(np.ravel(y)[i])), (x[i], sy(overlay[i]))], WHITE, 3)
    panel(d, grid, corrected, 330, below, i, AQUA, reveal=True, increasing=increasing)
    ticks(d, grid, increasing)
    return im


def grid_frame(t):
    section = scans.loc[:, 3660:3720]
    original = section.columns.to_numpy()
    grid = np.arange(3660, 3721, 1.5)
    raw = section.iloc[0].to_numpy()
    aligned = align(original, [raw], grid)[0]
    i = round((1 - t) * (len(grid) - 1))
    im, d = page("Linear interpolation", f"{grid[i]:,.1f} cm⁻¹")
    text(d, 38, 116, "Measured absorbance on the library grid", 19, WHITE, True)
    text(d, 1042, 116, "Spacing 2 cm⁻¹", 17, GOLD, anchor="rm")
    px = np.linspace(974, 100, len(original))
    sy = scale(raw, 145, 298)
    line(d, zip(px, sy(raw)), MUTED, 2)
    for u, v in zip(px, sy(raw)):
        dot(d, u, v, GOLD, 4)
    x, y = panel(d, grid, aligned, 330, "Resampled absorbance", i, AQUA, reveal=True)
    line(d, [(x[i], 145), (x[i], 305)], WHITE)
    dot(d, x[i], sy(aligned[i]), WHITE, 6)
    for u, v in zip(x[i:], y(aligned[i:])):
        dot(d, u, v, AQUA, 4)
    text(d, 1042, 338, "Spacing 1.5 cm⁻¹", 17, AQUA, anchor="rm")
    ticks(d, grid, False)
    return im


def sequence(t):
    """Pass the output of each operation to the next one."""
    grid = scans.columns.to_numpy()
    row = scans.iloc[[0]].to_numpy()
    stage = min(int(t * 3), 2)
    progress = min((t * 3 - stage) * 1.25, 1)
    i = round((1 - progress) * (len(grid) - 1))
    steps = ["Raw", "SG0", "SG0-SNV", "SG0-SNV-DT"]
    labels = ["Raw absorbance", "Smoothed absorbance", "Standardized scan", "Detrended scan"]
    before = transform(row, grid, steps[stage])[0]
    after = transform(row, grid, steps[stage + 1])[0]
    im, d = page("SG0  →  SNV  →  DT", f"Step {stage + 1} of 3")
    x, sy = panel(d, grid, before, 108, labels[stage], i, MUTED)
    if stage == 1:
        line(d, [(100, sy(before.mean())), (974, sy(before.mean()))], GOLD, 2)
    if stage == 2:
        line(d, zip(x, sy(before - after)), GOLD, 2)
    action = ["Fit a local quadratic", "Center and scale", "Subtract the quadratic baseline"]
    text(d, 1042, 116, action[stage], 18, GOLD, True, "rm")
    panel(d, grid, after, 330, labels[stage + 1], i, AQUA, reveal=True)
    ticks(d, grid, False)
    return im


def ranking(t):
    """Aggregate equally sized validation folds of the bundled simulation only."""
    im, d = page("Which combination predicts best?", "Simulated titrations", 720)
    fold = min(int(t * 6) + 1, 5)
    done = t >= 5 / 6
    values = scores[[f"fold_{i}" for i in range(1, fold + 1)]].to_numpy()
    rmse = np.sqrt(np.mean(values**2, axis=1))
    table = scores.assign(error=rmse).pivot(index="recipe", columns="model", values="error")
    text(d, 38, 116, "80 development soils", 19, WHITE, True)
    for j in range(5):
        x = 300 + j * 99
        fill = AQUA if j < fold else RULE
        d.rounded_rectangle((2 * x, 202, 2 * (x + 88), 264), 8, fill)
        text(d, x + 44, 116, f"Fold {j+1}", 15, INK if j < fold else MUTED, True, "mm")
    text(d, 1042, 116, "20 test soils set aside", 18, MUTED, anchor="rm")
    text(d, 38, 179, "Processing", 18, MUTED, True)
    for j, model in enumerate(["PLS-2", "PLS-5", "PLS-10", "Cubist"]):
        center = 350 + j * 196
        text(d, center, 179, model, 18, WHITE, True, "mm")
        for k, name in enumerate(RECIPES):
            v = table.loc[name, model]
            y = 222 + k * 41
            if not j:
                text(d, 38, y, name.replace("-", " → "), 18, WHITE)
            best = v == rmse.min()
            color = GOLD if best and done else AQUA if v == table[model].min() else PANEL
            d.rounded_rectangle(
                (2 * (center - 94), 2 * (y - 18), 2 * (center + 94), 2 * (y + 18)), 9, color
            )
            text(d, center, y, f"{v:.4f}", 18, INK if color != PANEL else WHITE, True, "mm")
    line(d, [(36, 636), (1044, 636)], RULE)
    text(d, 38, 674, "RMSE in pH units    /    lower is better", 18, MUTED)
    text(
        d,
        1040,
        674,
        "Selected across all 40 candidates" if done else "Lowest in each column so far",
        18,
        GOLD if done else AQUA,
        True,
        "rm",
    )
    return im


if __name__ == "__main__":
    scans, visnir = spectra(), spectra("visnir")
    scores = pd.read_csv("out/development.csv")
    save("atlas", atlas)
    save("alignment", grid_frame, 41)
    save("sequence", sequence, 121)
    for order in range(3):
        save(f"sg{order}", lambda t: filter_frame(t, order))
    for recipe in ("SNV", "DT", "MSC", "CR"):
        save(recipe.lower(), lambda t: correction(t, recipe))
    save("search", ranking, 95)
