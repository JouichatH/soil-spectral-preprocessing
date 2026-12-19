# Measured soil spectra

The spectra come from **World Agroforestry (ICRAF) and ISRIC – World Soil Information**, distributed through the [Open Soil Spectral Library, ICRAF–ISRIC collection](https://docs.soilspectroscopy.org/datasets/ICRAF_ISRIC.html), version 1.3. The collection is listed under [Creative Commons Attribution](https://creativecommons.org/licenses/by/4.0/). The linked dataset card describes the instruments, preparation and source publications.

| File | Selection from the library | Values |
| --- | --- | --- |
| [mir.csv](mir.csv) | 100 surface samples | 1,651 MIR absorbance channels from 650 to 3,950 cm⁻¹ |
| [visnir.csv](visnir.csv) | FS21_FS509, the first sample in the MIR file | 1,051 reflectance channels from 400 to 2,500 nm |

Both grids have a step of two in their respective units. The identifier is the library’s `id.layer_local_c`. I shortened the column names to numeric coordinates, cropped the ranges and rounded values to eight decimal places. There is no added noise or peak synthesis.

To check the scan in the animations, look up `FS21_FS509` in the library’s MIR file. The values in `scan_mir.3620_abs` and `scan_mir.3700_abs` round to **1.72008646** and **1.67297939**. These are the same two values used by the example to simulate this soil’s response.

To recreate the selection, join the [site table](https://storage.googleapis.com/soilspec4gg-public/datasets/ICRAF_ISRIC/ossl_soilsite_v1.3.csv.gz), [MIR file](https://storage.googleapis.com/soilspec4gg-public/datasets/ICRAF_ISRIC/ossl_mir_v1.3.csv.gz) and [VisNIR file](https://storage.googleapis.com/soilspec4gg-public/datasets/ICRAF_ISRIC/ossl_visnir_v1.3.csv.gz) by local layer ID. I kept layers with an upper depth of 0 cm and complete spectra in both source files. This left 655 IDs. Sort those IDs alphabetically and use pandas `sample(n=100, random_state=17)` without replacement.

The [animations](../GUIDE.md) use FS21_FS509 for the single-scan examples. SNV and MSC compare the first three rows. The illustrated MSC reference uses rows 4–19. The model search calculates its references separately inside each training fold.

Only the spectral values are laboratory measurements here. [The example](../example.py) generates initial pH and the response to simulated additions of titrant. The original titration study used a different soil collection.
