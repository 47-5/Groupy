This repository corresponds to the paper *Groupy: An open-source toolkit for molecular simulation and property calculation*

### Install

Download the source code:

`git clone https://github.com/47-5/Groupy.git`

One may create an environment using Anaconda:

`conda create -n groupy_env python=3.10`

`conda activate groupy_env`

Install for development:

`python -m pip install -e .`

Install visualization support when needed:

`python -m pip install -e ".[viewer]"`

Install desktop GUI support when needed:

`python -m pip install -e ".[gui]"`

Install Windows app packaging support when needed:

`python -m pip install -e ".[gui,package]"`

Install conversion and Gaussian input generation support when needed:

`conda install -c conda-forge openbabel` (**Do not** use `pip install openbabel`.)

Then one can enter `Groupy` in terminal to start Groupy.
OpenBabel is only required for conversion and Gaussian input generation workflows.
ASE is only required for molecular visualization workflows.

For non-interactive use, one can run commands such as:

`Groupy count --smiles C1CCCC1`

`Groupy calculate --smiles C1CCCC1`

`Groupy calculate --smiles Cc1ccc2ccc3ccccc3c2c1 --parameter-type simultaneous --extended`

For model-labeled output, use `Groupy models` to list models and
`Groupy predict --model mg-simultaneous --smiles CCO` to select one.
The default is `mg-stepwise`. Both built-ins are MG fits. The Python
[model integration guide](manual/PREDICTION_MODELS.md) explains how to register
your own fingerprint or graph callbacks; no trained ML weights are bundled.

`Groupy convert --input molecule.xyz --from xyz --to mol2 --output molecule.mol2`

To launch the desktop GUI after installing GUI support:

`Groupy-GUI`

The GUI supports SMILES text input, SMILES file import, 2D structure preview, property calculation, group counting, calculation/counting options, and CSV export.

To build a double-clickable Windows app folder:

`python scripts/build_windows_app.py`

The default build output is `dist/Groupy/Groupy.exe`. Use `--mode onefile` to build a single executable.

For a smaller package, build from a clean packaging environment instead of a broad development environment:

```powershell
conda create -n groupy_package -c conda-forge python=3.11 rdkit pandas numpy openpyxl tqdm joblib pyside6 pyinstaller
conda activate groupy_package
python -m pip install -e . --no-deps
python scripts\build_windows_app.py
```

The `_internal` folder contains bundled runtime libraries. Large MKL or BLAS DLLs usually come from the build environment and should not be deleted manually unless the packaged app is retested. Build from the clean conda-forge OpenBLAS packaging environment in `PACKAGING_SIZE_REPORT.md` to avoid bundling Intel MKL.
The build script removes the previous output folder before building so stale `_internal` files do not affect package-size checks. Use `--no-clean-dist` only for debugging.
Current packaging-size findings and optimization order are tracked in `PACKAGING_SIZE_REPORT.md`.

Before distributing a packaged app to ordinary users, follow `RELEASE_CHECKLIST.md`.

The desktop app is intended for ordinary users who need SMILES-based property calculation, group counting, and CSV export. Optional workflows have separate dependency requirements:

- Conversion and Gaussian input generation require OpenBabel from conda-forge and are not part of the default GUI workflow.
- Molecular visualization requires `.[viewer]` and ASE.
- A packaged Windows app should be tested on a clean Windows machine before distribution.
- Package size optimization is intentionally deferred until the user-facing workflow is stable, because removing runtime DLLs without retesting can break the executable.

For Python scripts or GUI integrations, use quiet batch calls:

```python
from groupy.gp_calculator import Calculator
from groupy.gp_counter import Counter

Calculator().calculate_mols("SMILES.txt", "calculate.csv", verbose=False)
Counter().count_mols("SMILES.txt", "count.csv", add_smiles=True, verbose=False)
```

Current fingerprints require one connected molecule with complete first-order coverage.
`Counter().get_group_fingerprint` now raises on rejected inputs by default.
For historical replay, legacy mode defaults to permissive matching. Low-level
`count_a_mol` keeps its previous fallback unless `strict=True` is set.

Batch counts keep rejected rows with an `error` and no feature values.
Use `Groupy count --strict` or `strict=True, continue_on_error=False` in the
count API to abort before exporting a bad batch. Check for errors before
extracting feature columns. Count and predict imports preserve empty rows.
Prediction results include a zero-based `sample_id` from the original batch.
Sorting the GUI does not reorder exports. Use **Export Errors** to locate
failed inputs or select a nonzero count to highlight the accepted atoms.

CI runs the smoke tests, source compilation check, `python -m build`, and a dry-run Windows app packaging command.

### Manual and Documentation

Current user manuals:

- [中文图文手册](manual/USER_MANUAL_zh.md) · [操作案例](manual/USER_MANUAL_zh.md#examples)
- [Illustrated user manual](manual/USER_MANUAL_en.md) · [Worked examples](manual/USER_MANUAL_en.md#examples)
- [Sample inputs](manual/samples/) · [Windows build guide](manual/WINDOWS_BUILD.md)

The [Groupy 3.0 manual](manual/Groupy_manual.md) is retained for historical reference. Generated API documentation can be found in the doc folder and should be kept separate from source documentation.


### MG model changes in 3.1.0.dev0

Select **Extended MG** in the GUI, pass `--extended` on the CLI, or use
`calculate_smiles("CCO", extended=True)` for nine additional property columns.
Stepwise remains the default. Autoignition temperature requires simultaneous parameters.
Only a subset of simultaneous boiling points has published covariance coverage.

Migration: liquid molar volume in records is now in **cm3/mol** as labeled.
Missing fitted coefficients produce blank properties with explanations in `note`.
The 424 fingerprint positions are unchanged but some counts differ. **Current** is
the default. To reproduce Groupy 3.0.0 model inputs, select **Legacy (3.0.0)**
under **Fingerprint** before **Count Groups**, or use:

```powershell
Groupy count --input SMILES.txt --fingerprint-version legacy --strict --include-zero --no-smiles --output counts_legacy.csv
```

Python: `Counter(fingerprint_version="legacy").get_group_fingerprint("CCO")`
from `groupy.gp_counter`. The same keyword works with `count_smiles` and
`count_many_smiles`. Built-in MG predictions always use current rules.
Revalidate trained models before switching. See the [audit and migration notes](manual/GC_AUDIT.md).

### Compare Both MG Fits

Built-in MG predictions include a sortable `prediction_status`, a structural
`domain_warning` and column-specific `property_notes` (JSON in CSV). In the GUI,
select a row for details or hover over a property. These are review prompts,
not confidence scores. See the [status guide](manual/USER_MANUAL_en.md#mg-status).
The older `calculate` interfaces keep their columns.

From a source checkout, replay the [fusion measurements](manual/validation/README.md):

```powershell
python -m scripts.validate_properties manual/validation/fusion.csv --output fusion-validation.json
```

The report includes coverage, residuals and a comparison on matching observations.
This small literature sample has not been checked for overlap with the original fitting data.

The [CritProp comparison](manual/validation/CRITPROP.md) covers normal boiling
points, critical temperatures and pressures, and vaporization enthalpies at
the boiling point for 5,344 molecules. See the [matched metrics by chemical
family](manual/validation/critprop-paired.csv) or use `--paired-csv` to export
the same breakdown for your own reference values.
