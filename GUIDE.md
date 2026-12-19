# Reading a soil spectrum

[Back to the comparison](README.md) · [Processing code](preprocessing.py) · [Data sources](samples/README.md)

A single soil scan gives a row of values. Each column tells us how strongly the sample absorbs or reflects light at a particular position in the spectrum. In the mid-infrared (MIR), vibrations of bonds in minerals, water and organic matter contribute overlapping bands. Grinding and packing can also change how light scatters. A model can pick up both effects.

The starting point here is **FS21_FS509**, a surface sample from the [ICRAF–ISRIC collection](https://docs.soilspectroscopy.org/datasets/ICRAF_ISRIC.html). The MIR plots show absorbance. Read them from high to low wavenumber, as in the [titration paper](https://doi.org/10.1016/j.geoderma.2025.117645). The code stores columns in increasing order so the sign of a derivative is unambiguous.

## Putting scans on the same grid

A column must represent the same wavenumber for every soil. I crop to a shared range and use linear interpolation between neighboring measurements. The white dot follows the interpolated value. A finer grid adds points but cannot recover detail the instrument missed.

![A measured peak on a 2 cm⁻¹ grid resampled at 1.5 cm⁻¹ intervals](assets/alignment.gif)

In the titration study, each soil had four replicate scans. We used their mean spectrum and a 650–3,950 cm⁻¹ grid at 1.5 cm⁻¹ intervals. The animation illustrates that spacing over a short interval. The comparison below uses the library’s 2 cm⁻¹ spacing.

## One moving window, three outputs

Follow the gold curve through the band near 3,620 cm⁻¹. A [Savitzky–Golay filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html) fits a quadratic to 11 adjacent values. At the center, we can keep its height, slope or curvature. The same window spans 20 cm⁻¹ on this grid. At the two ends of the full spectrum the code mirrors neighboring values.

### SG0 · Smoothing

Keep the fitted height. Around a narrow peak the smoothed curve can lose some amplitude. A wide window can also merge neighboring features.

![A moving quadratic fit gives the filtered absorbance at each center](assets/sg0.gif)

### SG1 · First derivative

Keep the slope. A constant vertical offset disappears. The derivative crosses zero at the top of a smooth peak and changes sign on either side. A rise from left to right on this reversed axis gives a negative slope with respect to increasing wavenumber.

![Positive and negative lobes of the first derivative around the measured peaks](assets/sg1.gif)

### SG2 · Second derivative

Keep the curvature. The sharp peak near 3,620 cm⁻¹ becomes a negative trough. A linear baseline disappears, but small fluctuations can become prominent. Check noisy regions before using this transformation.

![Negative curvature beneath the crest of the narrow peak](assets/sg2.gif)

## SNV · Standard normal variate

Subtract each scan’s own mean, then divide by its standard deviation across channels. Each color follows a different measured soil. Look at the broad band on the left and the sharper features on the right. Some offsets shrink while differences in shape remain.

![Three measured MIR spectra before and after within-scan standardization](assets/snv.gif)

SNV uses the population standard deviation. It can remove useful intensity differences along with variation from sample preparation. A flat scan has no scale and needs investigation.

## DT · Quadratic detrending

The gold line is a quadratic fitted across the **whole** standardized scan. The vertical distance from the line becomes the residual below. Unlike the moving SG window, detrending estimates a single broad baseline. It can also remove part of a broad absorption band.

![A quadratic fitted across the scan and the residual after subtraction](assets/dt.gif)

## Combining steps

Read `SG0-SNV-DT` from left to right. The lower curve in one step becomes the upper curve in the next. Watch the vertical scale change when the smoothed scan is standardized.

![Smoothing, standardization and detrending applied in sequence to FS21_FS509](assets/sequence.gif)

| Recipe | What the model receives |
| --- | --- |
| Raw | Original absorbance on the shared grid |
| SG0 | Smoothed absorbance |
| SG1 | Local slope |
| SG2 | Local curvature |
| SNV | Standardized absorbance |
| SG0-SNV | Standardized smoothed absorbance |
| SNV-DT | Residual after subtracting the trend from the standardized scan |
| SG0-SNV-DT | Residual after smoothing, standardizing and removing the trend |
| SG1-SNV | Standardized slopes |

These are the nine views in Figure 3. Two further methods from my spectral processing code are useful for comparison.

## MSC · Multiplicative scatter correction

For each scan, fit a straight line relating its values to a reference spectrum across all channels. Subtract the fitted intercept and divide by the slope. The gold reference here is the mean of 16 other library scans. SNV uses only the scan at hand. [MSC](https://chemotools.org/methods/generated/chemotools.scatter.MultiplicativeScatterCorrection.html) depends on which soils define the reference.

![Three measured scans aligned to a common reference spectrum](assets/msc.gif)

MSC is the tenth option in the search. Each fold computes a new mean from its training soils, one scan per soil. The same reference is used unchanged on that fold’s validation soils.

## Continuum removal for reflectance

The last example switches to the **visible and near-infrared reflectance** of the same sample. Wavelength increases to the right. The gold line joins the upper points of the spectrum with straight segments. Dividing reflectance by this [upper envelope](https://www.nv5geospatialsoftware.com/docs/continuumremoval.html) puts the continuum at one and makes absorption features appear as dips.

![Measured reflectance from 400 to 2,500 nm divided by its upper envelope](assets/cr.gif)

The selected wavelength range affects the envelope. This example stands on its own, outside the MIR absorbance comparison.

[Compare recipes on held-out soils →](README.md#choosing-a-recipe)
