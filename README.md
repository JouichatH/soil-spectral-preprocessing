# Soil spectral preprocessing

When I was modelling soil titration curves, I wanted to know which details in a mid-infrared (MIR) scan helped predict how a soil responds to lime. Should I keep the original absorbance, remove a baseline or use the slope of each band?

[Reconstructing soil acidity neutralization curves using Machine learning and chemical or spectral soil signatures](https://doi.org/10.1016/j.geoderma.2025.117645) · Geoderma

[Study design](METHODS.md) · [Animated guide](GUIDE.md) · [Compare combinations](search.py) · [Measured spectra](samples/README.md) · [Titration model](https://github.com/JouichatH/soil-titration)

## How I compared preprocessing methods

I trained models to predict the change in pH at each lime dose. The example fits each combination on the same training soils and scores it on whole curves from other soils.

**Data and models.** The original titration training data and trained models are confidential. The animations use public, measured soil spectra. The example fits new models using those spectra and simulated pH responses.

![Median absorbance and eight transformations across 100 measured soils, with a marker at the same wavenumber in every panel](assets/atlas.gif)

*MIR spectra of 100 surface soils from the [ICRAF–ISRIC library](https://docs.soilspectroscopy.org/datasets/ICRAF_ISRIC.html). I processed each scan separately. At each wavenumber, the line shows the median, the darker band spans the 25th–75th percentiles and the lighter band spans the 5th–95th percentiles. The circles track the same wavenumber across all nine panels. [Follow a single soil](GUIDE.md#one-soil-nine-views) to see how a peak becomes a slope or a trough.*

The [guide](GUIDE.md) walks through interpolation, Savitzky–Golay smoothing and derivatives, standard normal variate (SNV), detrending (DT), multiplicative scatter correction (MSC) and continuum removal. It also shows [how the steps fit together](GUIDE.md#combining-steps).

## What worked in the titration study

In our [Geoderma paper](https://doi.org/10.1016/j.geoderma.2025.117645), the leading preprocessing choice changed with the inputs. For 418 soils from eastern North America, Table 2 reports the following ten-fold results for predicting the change in pH with Cubist.

| Model inputs | Top-ranked recipe | Mean RMSE (pH units) | Mean R² |
| --- | --- | ---: | ---: |
| Spectrum and cumulative dose | SNV | 0.18 | 0.93 |
| Spectrum, cumulative dose and initial pH | First derivative → SNV | 0.18 | 0.94 |

<details>
<summary>See Figure 3 from the paper</summary>

![Original absorbance and eight processed views of the measured soil collection](assets/figure-3.png)

*Figure 3. The lines and bands summarize the 5th, 25th, 50th, 75th and 95th percentiles across soils. Hamza Jouichat and Lotfi Khiari, [Geoderma 465, 117645](https://doi.org/10.1016/j.geoderma.2025.117645), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original artwork rendered as PNG.*

</details>

## Choosing a recipe

The runnable example uses **100 measured MIR spectra and simulated titrations**. The [generator](example.py) uses the difference in absorbance at 3,620 and 3,700 cm⁻¹ to vary the simulated pH response. That relationship is invented for teaching.

1. **Set aside 20 soils.** Keep every reading from a soil together. Otherwise, the same spectrum could appear in training and validation at different doses.
2. **Compare 40 combinations.** Try the nine views above and MSC with partial least squares regression (PLS) using 2, 5 or 10 components, or with Cubist using five committees. Every combination sees the same five [grouped folds](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) on the other 80 soils.
3. **Score predictions on unseen curves.** Predict the change from initial pH at each dose. Average squared errors within each soil, average those values over soils and take the square root. A long curve then has the same weight in the score as a short one.
4. **Refit the lowest-error combination** on all 80 development soils. Evaluate it once on the 20 reserved soils.

![Four horizontal bar plots compare the cumulative validation RMSE for ten preprocessing choices with each model](assets/search.gif)

*Cumulative validation RMSE for simulated titrations, in pH units. Each frame adds 16 soils from one fold. The pink bar marks the lowest RMSE in each panel. The horizontal scales differ, so use the printed values to compare models. All 20 test soils remain outside this comparison.*

In the example, **SG0 → SNV → DT with Cubist** scored 0.0747 pH units in cross-validation, compared with 0.0819 for raw absorbance with Cubist. The raw scan did better in folds 2 and 3. The selected combination scored 0.0807 on the held-out soils. These numbers describe the simulated task. The different ranking in the paper is a good reason to repeat the comparison for each new target.

## Run locally

Tested with Python 3.12. The [sample files](samples/README.md) are included.

```sh
python -m pip install -r requirements.txt
python -m unittest
python search.py
```

Open `out/development.csv` for the full ranking and individual fold scores. The selected model’s predictions are in `out/held_out.csv`. To rebuild the animations, install `requirements-figures.txt` and run `python illustrate.py` after the search.

For a separate comparison with and without initial pH, run `python study.py`. It uses all nine paper transformations, a development search, a holdout and a secondary tenfold assessment. An optional [Bayesian search](METHODS.md) tunes PLS components and Cubist settings separately for each treatment.

## Use your own measurements

Put one averaged absorbance spectrum per row in `data/scans.csv`. Use `soil_id` as the first column, followed by increasing, equally spaced wavenumbers in cm⁻¹. In `data/readings.csv`, supply one row per addition with `soil_id`, `initial_ph`, cumulative `volume_ml` and observed `ph`.

```python
import pandas as pd
from search import run, soil_rmse

scans = pd.read_csv("data/scans.csv", index_col="soil_id")
readings = pd.read_csv("data/readings.csv")
scores, test = run(scans, readings)
print(scores.head())
print(soil_rmse(test, test.predicted_gain))
```

The code filters at the full input resolution, then keeps every tenth channel to make the demo faster. Initial pH and volume bypass spectral processing. Check the spacing and window width for your instrument. If you want to try other recipes, define them in [preprocessing.py](preprocessing.py) before looking at test errors. Use `split_soils` and `compare` on the development set while exploring. Group by profile or site instead if that is the unit you need to generalize to.
