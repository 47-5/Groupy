# Groupy User Manual

[中文版](USER_MANUAL_zh.md) · Version **3.1.0.dev0** · 12 December 2026

[Quick start](#start) · [Installation](#install) · [Desktop](#gui) · [Status](#mg-status) · [Properties](#properties) · [Groups](#groups) · [Fingerprints](#fingerprints) · [Accuracy](#validation) · [Interactive menu](#interactive) · [CLI](#cli) · [Python](#python) · [Examples](#examples) · [Optional tools](#extras) · [Troubleshooting](#faq) · [Migration](#compatibility) · [Citation](#citation)

## 1. Choose how to run Groupy

Groupy reads molecular structures as SMILES strings. For one molecule or a whole table, you can estimate pure-component properties with the Marrero–Gani (MG) group-contribution method, inspect where each group occurs or export molecular fingerprints.

| Interface | Try ethanol (`CCO`) | Best for |
| --- | --- | --- |
| [Desktop GUI](#start) | Double-click `Groupy.exe` or run `Groupy-GUI`, enter `CCO` and click **Calculate Properties** | Inspect structures and groups, review results and export tables |
| [Interactive terminal menu](#interactive) | Run `Groupy`, then enter `1` followed by `CCO` | Follow prompts without memorizing options |
| [Command line (CLI)](#cli) | Run `Groupy predict --smiles "CCO"` in a terminal | One-off commands, batches and server scripts |
| [Python API](#python) | In Python, run `from groupy.api import predict_smiles`, then `print(predict_smiles("CCO")["Tb/K"])` | Work directly with results in scripts or notebooks |

With default settings, all four return **313.569** for ethanol's `Tb/K`. The Windows desktop archive alone provides the GUI. For terminal commands and the Python API, [install the Python package](#install) and activate the environment where you installed it.

- **New to the Windows app?** Start with ethanol, then try a [batch import](#examples).
- **Evaluating a prediction for research?** Check the [notes for your target property](#mg-status) and the [errors for related compounds](#validation).
- **Reproducing earlier work?** Keep the original inputs and check the [fit, fingerprint version and units](#compatibility). The two built-in choices are MG fits. The app ships no machine learning weights.

<a id="start"></a>

## 2. Quick start: normal boiling point of ethanol

1. **Extract the entire Windows desktop archive** into a new directory. Keep `_internal` next to `Groupy.exe` and double-click `Groupy.exe`. If you have the source code only, see [Installation](#install).
2. Type `CCO` in the upper left. The preview should show two bonds ending in OH. SMILES is case-sensitive; `O` is the letter, not zero.
3. Keep `MG - Stepwise` selected and `Hydrocarbon check` on. Leave `Extended MG` off. Click **Calculate Properties**.
4. Find `Tb/K` in the table. This version returns **313.569 K**. Click **Export CSV** and save as `ethanol.csv`.

![Ethanol in the desktop app: CCO, the Stepwise fit and Tb/K on the left, the structure and No flags on the right](images/quickstart.png)

*Figure 1. Scroll horizontally for additional columns. The panel on the right explains why hydrocarbon-only results were skipped. Use 313.569 K to check the setup; it is a model estimate, not a measurement.*

<a id="install"></a>

## 3. Installation and startup

**Windows desktop users** do not need Python. This guide covers the development version above. Existing executables do not update when the source changes. A source archive without `Groupy.exe` requires the steps below or a matching desktop build from the distributor.

**CLI and Python users** need Python 3.10 or newer. Open a Conda-enabled terminal in the [project root](../README.md) containing `pyproject.toml`. A dedicated environment is recommended:

```powershell
conda create -n groupy_env -c conda-forge python=3.11 rdkit pandas numpy openpyxl tqdm joblib
conda activate groupy_env
python -m pip install -e .
Groupy models
```

For the desktop interface, run in the same environment:

```powershell
python -m pip install -e ".[gui]"
Groupy-GUI --check
Groupy-GUI
```

On subsequent visits, activate the environment and run `Groupy-GUI`. The installed `Groupy` command is a separate CLI entry point. Core calculations and 2D previews do not need Open Babel. Maintainers can follow the [Windows build guide](WINDOWS_BUILD.md).

<a id="gui"></a>

## 4. Desktop workflow

### Input and import

Enter one SMILES per line, without names, numbers or comments. The preview uses the first nonempty entry, even if it is invalid. **Import File** replaces the current input.

| Format | Requirements | Try it |
| --- | --- | --- |
| TXT | UTF-8, one SMILES per line, no header | [Five statuses](samples/diagnostics.txt) |
| CSV | Comma-separated, with a lowercase `smiles` header | [Four hydrocarbons](samples/fuels.csv) |
| XLSX | Put `smiles` in the header of the first worksheet; format the column as text | Save the CSV above as XLSX |

Only the `smiles` column is read. Names, measurements and custom IDs are not copied. Results may contain canonical SMILES, for example `COC(C)=O` instead of `CC(=O)OC`. **Keep the original table and row order**; do not join solely on the SMILES text.

### Run and export

| Task | Action | Settings and behavior |
| --- | --- | --- |
| Estimate properties | **Calculate Properties** | `Model` selects the fit. `Extended MG` adds properties and available intervals. `Hydrocarbon check` limits hydrocarbon-derived estimates. |
| Count groups | **Count Groups** | `Fingerprint` selects the rules. `Show zero groups` includes absent groups. `Include SMILES` keeps the structure column. |
| Check the structure | Select a result row or a nonzero group cell after counting | The preview follows the row. See [Figure 3](#groups) for highlights. |
| Save everything | **Export CSV** | Exports the current results in input order. Sorting by a column header changes the display only. |
| Save failed rows | **Export Errors** | Only rows with `error`, with zero-based `sample_id`, input SMILES and error message. |

Run again after changing settings or input. Both tasks share the results table; export before switching to keep both outputs. **Cancel** requests a stop. Wait for processing to finish; the previous completed results remain available.

<a id="mg-status"></a>

### Reading MG status

Import [diagnostics.txt](samples/diagnostics.txt) and calculate with the defaults in Figure 1. Select the second row (`Sample 1`) and compare the notes on the right with the empty `Tb/K` cell.

![Five MG statuses: glutaric acid is Partial because t_001 lacks a boiling point coefficient, while Tc is populated](images/diagnostics.png)

*Figure 2. Only one of five entries failed to parse. Glutaric acid lacks a normal boiling point estimate but still has an estimated critical temperature of 807.356 K.*

| Sample | Input | Display / CSV `prediction_status` | What to do |
| ---: | --- | --- | --- |
| 0 | `OO` | Review / `review` | There is no carbon here. Read the structure and property warnings before using any numbers. |
| 1 | `O=C(O)CCCC(=O)O` | Partial / `partial` | Some coefficients for `t_001` are missing. Check each target separately. Never fill missing estimates with zero. |
| 2 | `CCO` | No flags / `no_flags` | No implemented check fired. Accuracy is not guaranteed, and skipped columns may be blank. |
| 3 | `invalid` | Failed / `error` | Read `error` first, correct the structure and rerun. A question mark `?` is not a number. |
| 4 | `CN(C)C` | Unavailable / `unavailable` | The structure was recognized but none of the requested direct MG estimates is available. Molar mass can still appear. |

When several conditions apply, the first of `error → unavailable → review → partial → no_flags` wins. **Export Errors saves only Sample 3 here.** When filtering a particular property, also inspect:

- `domain_warning`: flags carbon-free structures, nonzero net charge or unpaired electrons. An empty string does not establish a validated domain.
- `property_notes`: reasons keyed by output column, a dictionary in Python and JSON in CSV. Even numeric results can need review, for example unexpected temperature ordering (Tm ≥ Tb) or negative solubility parameters.
- `note` is a short summary; `error` describes failures. Skipping hydrocarbon-only values, Stepwise autoignition temperature or a missing boiling point interval does not by itself produce `partial`.

<a id="properties"></a>

## 5. Properties, units and missing values

### Default output

Names below preserve the exact spelling, including `KJ`. Temperatures are in kelvin; subtract 273.15 to obtain degrees Celsius. Entries 2 through 12 are the 11 direct MG estimates. The others come from the structure or are derived quantities.

| Exact column name | Meaning and unit |
| --- | --- |
| `molar_mass` | Molar mass from the structure, g/mol |
| `flash_point/K` | Flash point, K |
| `Tm/K` | Melting point, K |
| `Tb/K` | Normal boiling point, K |
| `Tc/K` | Critical temperature, K |
| `Pc/bar` | Critical pressure, bar |
| `Vc/(cm3/mol)` | Critical molar volume, cm³/mol |
| `delta_G/(KJ/mol)` | Gibbs energy of formation, kJ/mol |
| `delta_Hf/(KJ/mol)` | Enthalpy of formation, kJ/mol |
| `delta_Hvap/(KJ/mol)` | Enthalpy of vaporization **at 298 K**, kJ/mol |
| `delta_Hfus/(KJ/mol)` | Enthalpy of fusion, kJ/mol |
| `molar_volume/(cm3/mol)(default298K)` | Liquid molar volume, default 298 K, cm³/mol |
| `density/(g/cm3)` | Liquid density from molar mass and liquid molar volume, g/cm³ |
| `delta_Hc/(KJ/mol)` | Heat released on combustion of a hydrocarbon, kJ/mol; normally positive, unlike a signed reaction enthalpy |
| `mass_calorific_value_h/(MJ/kg)` | Mass-specific calorific value for hydrocarbons, MJ/kg |
| `ISP` | Legacy empirical specific impulse estimate, s |

By default, only hydrocarbons receive the last three estimates. All three require the enthalpy of formation. Turning off `Hydrocarbon check` does not extend the empirical formulas to new chemical classes. Density is blank if liquid molar volume is unavailable.

### Additional columns with Extended MG

| Exact column name | Meaning and unit |
| --- | --- |
| `logKow` | Base-10 logarithm of the octanol/water partition coefficient, dimensionless |
| `delta_Hvap_Tb/(kJ/mol)` | Enthalpy of vaporization **at the normal boiling point**, kJ/mol |
| `delta_Svap_Tb/(J/mol/K)` | Entropy of vaporization at the normal boiling point, J/(mol·K) |
| `Hansen_D/(MPa^0.5)` | Hansen dispersion component, MPa½ |
| `Hansen_P/(MPa^0.5)` | Hansen polar component, MPa½ |
| `Hansen_H/(MPa^0.5)` | Hansen hydrogen-bonding component, MPa½ |
| `Hildebrand/(MPa^0.5)` | Hildebrand solubility parameter, MPa½, fitted independently |
| `acentric_factor` | Acentric factor, dimensionless |
| `autoignition_temperature/K` | Autoignition temperature, K, Simultaneous only |
| `Tb_standard_error/K` | Standard error of the normal boiling point from parameter covariance, K |
| `Tb_95_low/K` | Lower 95% confidence limit for the normal boiling point, K |
| `Tb_95_high/K` | Upper 95% confidence limit for the normal boiling point, K |

**Intervals are available for a subset of molecules.** The last three columns require `MG - Simultaneous`, `Extended MG` and coverage of every nonzero group by the covariance submatrix in Table 7 of the paper. [Example D](#interval) compares two rows. The interval reflects parameter uncertainty, not a prediction interval for a new measurement. It does not account for incorrect group assignment.

**Blank does not mean zero.** If a contributing group lacks a coefficient or the formula is undefined, that estimate is `None` in Python, `null` in JSON and blank in the CSV and GUI. A coefficient explicitly reported as zero still contributes zero. If the whole row failed, check `error` first.

<a id="groups"></a>

## 6. Group contributions and highlights

MG weights each group count by a property-specific coefficient, then applies the equation for that property. Ethanol (`CCO`) has one each of `f_001` (CH₃), `f_002` (CH₂) and `f_029` (OH). Switching fits can change the estimated normal boiling point without changing these counts.

Import [groups.txt](samples/groups.txt), leave **Current** selected and click **Count Groups**. For aspirin in the fourth row, click the **1** in column `f_032` and inspect the red circles.

![Aspirin group f_032 highlights the aromatic attachment carbon, the carboxyl carbon and two oxygen atoms](images/groups.png)

*Figure 3. The aC–COOH group (`f_032`) includes the aromatic carbon bonded directly to the carboxyl group. Compare acetic acid in row one: `f_031` represents COOH alone. The circles mark assigned atoms; a red oxygen label alone does not indicate selection.*

| Order | Columns | Role |
| --- | --- | --- |
| First | `f_001` to `f_220` | Assign basic units in priority order without reusing an atom |
| Second | `s_001` to `s_130` | Capture neighboring groups and substitution patterns |
| Third | `t_001` to `t_074` | Capture longer-range combinations and ring systems |

Higher-order matches may partially overlap. Within an order, a larger set takes precedence over a set contained in it. Highlights show **accepted atoms**, not every raw SMARTS hit. The paper provides group definitions; the SMARTS are Groupy's implementation. See the [424 group IDs, source tables and test examples](../tests/data/mg_groups.tsv) and the [matching audit](GC_AUDIT.md).

<a id="fingerprints"></a>

## 7. Exporting a 424-component fingerprint

A fingerprint contains **220 + 130 + 74 integer counts** in first-, second- and third-order sequence, not binary flags. By default the table shows only groups present in the batch. Absent groups count as zero for a successful row.

1. Choose `Current` for new work. Use `Legacy (3.0.0)` only to reproduce inputs for a model trained with those rules. This choice does not change property predictions.
2. Check `Show zero groups`, clear `Include SMILES` and click **Count Groups** again. Check your inputs and failures before exporting.
3. For training or inference, use the [strict export command](#cli). Verify **424 columns, their order and the row count**. Save an input index and the original SMILES separately. The vector has no version field.

Permissive Legacy counting can yield unusable vectors. The GUI display options do not enforce `--strict`. Do not treat errors or unassigned atoms (`f_218`) as valid all-zero features.

<a id="validation"></a>

## 8. Assessing accuracy

Check the **target property** against measurements for structurally related compounds under comparable conditions. Both fits use the same method, so agreement is not independent validation. Do not treat salts, mixtures or disconnected fragments as a single neutral pure component.

![Melting points of n-alkanes from C14 to C30: both curves fall below the measurements, with larger differences at the shorter end](images/melting-en.png)

*Figure 4. [Measurements and attribution](validation/README.md) from Mehling et al. (2025), Table 1. Both fits underestimate the melting points of all 17 n-alkanes shown. For n-tetradecane, Stepwise gives 229.050 K versus 278.8 K measured, despite No flags.*

### Six properties checked against measurements

The first four rows use the [CritProp comparison](validation/CRITPROP.md) (5,344 distinct molecules). The last two use [23 pure compounds](validation/fusion.csv), including the 17 in Figure 4. Each metric is **Stepwise / Simultaneous**, evaluated on the same records predicted by both fits.

| Property | Predicted by both / measured | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Tb (K) | 4967 / 5188 | 11.411 / 11.464 | 20.846 / 20.673 | 0.964 / 0.964 |
| Tc (K) | 1007 / 1116 | 21.435 / 21.434 | 40.321 / 40.319 | 0.883 / 0.883 |
| Pc (bar) | 869 / 964 | 2.776 / 2.472 | 6.805 / 6.034 | 0.806 / 0.847 |
| ΔHvap(Tb) (kJ/mol) | 283 / 367 | 1.930 / 1.936 | 3.285 / 3.287 | 0.883 / 0.882 |
| Tm (K) | 23 / 23 | 34.630 / 31.509 | 40.825 / 38.808 | −1.793 / −1.524 |
| ΔHfus (kJ/mol) | 23 / 23 | 6.016 / 6.413 | 8.281 / 8.377 | 0.825 / 0.821 |

- Coverage is the fraction with predictions. For Tb, 4967/5188 means 95.74% coverage, **not accuracy**. MAE is mean absolute error; RMSE weights large errors more heavily. Both have the units of the target. Negative R² means greater squared error than simply using this sample's measured mean.
- Overlap with the original fitting data cannot be ruled out. These are not independent test scores. Simultaneous gives lower overall Pc MAE, but not for alkanes or aromatics in the [category breakdown](validation/critprop-paired.csv). Neither fit is best for every task.
- Do not transfer these errors to other properties. Autoignition estimates outside the plotting range of Figure S7(r) trigger a warning. Plot limits are not validated applicability limits. Estimated flash points and autoignition temperatures cannot replace measured safety data.

## 9. Using Groupy in a terminal

<a id="interactive"></a>

### 9.1 Interactive menu: follow the prompts

Activate the [installation environment](#install) and run either `Groupy` or `Groupy interactive` in a terminal. Both open the same menu. At `what to do?`, type an option and press Enter. Enter SMILES and paths at subsequent prompts without enclosing quotes.

**Example: predict ethanol's properties, then count its groups.** Enter one line at each prompt in the same session:

```text
1
CCO
n
2
CCO
y
n
q
```

- `1 → CCO → n`: look for `'Tb/K': 313.569` in the results. Answer `n` to skip export and return to the main menu.
- `2 → CCO → y → n`: answer `y` at `clear mode?` to show only nonzero groups: `{'f_001': 1, 'f_002': 1, 'f_029': 1}`. Answer `n` instead to show all 424 counts. The final `n` skips export.
- `q`: exit at the main menu. Answering `y` at the export prompts would save `CCO_calculate.csv` and `CCO_count.csv` respectively.

| Main menu | Action | Prompts or output |
| --- | --- | --- |
| `0` | View a 3D structure | Choose `1` for SMILES or `2` for a file path and format. Requires a graphical desktop and [ASE](#extras). |
| `1` / `2` | Predict properties / count groups for one molecule | Enter a SMILES string, then choose whether to export as above. |
| `3` / `-3` | Batch prediction / parallel batch prediction | `batch_calculate_results.csv` / `batch_calculate_results_mpi.csv` |
| `4` / `-4` | Batch counting / parallel batch counting | `batch_count_result.csv` / `batch_count_result_mpi.csv` |
| `5` | Generate XYZ or Gaussian inputs, or convert files | In this submenu, `help` lists formats and `0` returns to the main menu. See [optional dependencies](#extras). |
| `q` | Quit | Enter lowercase `q` at the main menu. |

**Batch example:** start the menu from the project root, choose `3` and enter `manual/samples/fuels.csv`. Look for four data rows in `batch_calculate_results.csv` in the working directory. Output names are fixed, so move results you want to keep before rerunning. Remove blank records first: batch prediction skips them while batch counting preserves them.

For `-3` or `-4`, the file path is followed by prompts for the number of workers and batch size. Try `2` and `auto`. The label `mpi` is historical: these options use joblib on the local machine and do not require `mpirun`.

**The original menu uses current group rules** and the default Stepwise fit. For model selection, extended properties or [reliability notes](#mg-status), use the GUI, `Groupy predict` or the Python API. Menu count exports include additional columns such as `index`. For exactly 424 feature columns or Legacy rules, see [strict export](#cli) below.

<a id="cli"></a>

### 9.2 Command line: run a subcommand directly

Run from the source root. Quote SMILES containing special characters such as parentheses, and paths containing spaces. For `predict` and `count` choose either `--smiles` or `--input`. Without `--output` they print JSON. Use new output names to avoid overwriting files.

```powershell
Groupy --help
Groupy models
Groupy predict --smiles "CCO"
Groupy predict --input manual/samples/fuels.csv --output predictions.csv
Groupy predict --model mg-simultaneous --extended --input manual/samples/tb_interval.txt --output intervals.csv
Groupy count --smiles "CC(=O)O"
Groupy count --input manual/samples/groups.txt --output groups.csv
```

**Strict matrix export**: use the first command for new work or the second for historical inputs. These valid inputs give four data rows and 424 columns each. With `--strict`, the first failure returns a nonzero exit code before writing results. An older file can still exist, so check the exit code.

```powershell
Groupy count --input manual/samples/fuels.csv --strict --include-zero --no-smiles --output current.csv
Groupy count --input manual/samples/fuels.csv --fingerprint-version legacy --strict --include-zero --no-smiles --output legacy.csv
```

**For the older column layout**, use `calculate`. Parameter names are `step_wise` and `simultaneous`, not the model IDs used by `predict`. Both property commands accept `--extended` and `--no-check-hydrocarbon`. The latter disables the hydrocarbon filter; normally leave it enabled.

```powershell
Groupy calculate --smiles "CCO" --parameter-type step_wise
Groupy calculate --input manual/samples/fuels.csv --parameter-type simultaneous --extended --output properties.csv
```

Each subcommand accepts `--help`, for example `Groupy count --help`.

<a id="python"></a>

## 10. Python API

Run each block independently from the source root. Use `groupy.api` for new scripts.

### Predict one molecule

```python
from groupy.api import list_models, predict_smiles

print(list_models())
row = predict_smiles("CCO", model="mg-simultaneous", extended=True)
print(row["Tb/K"], row["prediction_status"])  # 323.381 no_flags
print(row["property_notes"].get("Tb_95_low/K"))
```

### Keep failed rows and examine one target

```python
from groupy.api import load_smiles_file, predict_many_smiles, write_records_csv

inputs = load_smiles_file("manual/samples/diagnostics.txt", preserve_missing=True)
rows = predict_many_smiles(inputs)
write_records_csv(rows, "diagnostics.csv")

for row in rows:
    i = row["sample_id"]
    if "error" in row:
        print(i, inputs[i], row["error"])
        continue
    key = "Tb/K"
    print(i, row["prediction_status"], row[key], row["domain_warning"],
          row["property_notes"].get(key, ""))
```

`sample_id` is the zero-based input position. `model_id` identifies the fit. For built-in MG models, `model_version` is the Groupy version and `fingerprint_version` identifies the group rules. Pass a list or another iterable of strings to batch functions, not a single string.

### Atom indices and strict fingerprints

```python
from groupy.api import count_many_smiles, count_smiles, write_records_csv
from groupy.gp_counter import Counter

print(count_smiles("CC(=O)O"))
counter = Counter()
print(counter.matched_atoms("CCO")["f_029"])  # [(2,)]
vector = counter.get_group_fingerprint("CCO")
assert len(vector) == 424

matrix = count_many_smiles(
    ["CC(=O)O", "CCO"], fingerprint_version="current",
    include_zero=True, include_smiles=False, strict=True, continue_on_error=False,
)
assert len(matrix) == 2 and all(len(row) == 424 for row in matrix)
write_records_csv(matrix, "features.csv")
```

`matched_atoms` uses zero-based indices in the molecule used for counting, not character offsets in SMILES. `count_many_smiles` normally retains error rows. Use both `strict=True` and `continue_on_error=False` to validate strictly and stop at the first error. For older vectors, use `Counter(fingerprint_version="legacy").get_group_fingerprint("CCO", strict=True)`.

### Compatibility functions and lower-level classes

```python
from groupy.api import calculate_many_smiles, calculate_smiles
from groupy.gp_calculator import Calculator
from groupy.gp_counter import Counter

print(calculate_smiles("CCO", parameter_type="step_wise")["Tb/K"])
print(calculate_many_smiles(["CCO", "CCCCCC"], parameter_type="simultaneous")[0]["Tb/K"])
path = "manual/samples/fuels.csv"
Calculator().calculate_mols(path, properties_file_path="calc.csv", verbose=False,
                            continue_on_error=False)
Counter().count_mols(path, count_result_file_path="counts.csv", add_smiles=True,
                     verbose=False)
```

`calculate_smiles` and `calculate_many_smiles` retain the older layout. For provenance, sample indices and structured diagnostics use `predict_smiles` and `predict_many_smiles`. See the [model interface notes](PREDICTION_MODELS.md) for details.

<a id="examples"></a>

## 11. Four worked examples

All inputs are in [samples](samples/). When browsing online, download the raw files rather than saving the web page. The numbers below are reproducibility checks for this version, not experimental values.

### A. Compare four hydrocarbons

Import [fuels.csv](samples/fuels.csv), calculate with **MG - Stepwise** and export `predictions.csv`. Check `sample_id` and the three columns below. Sort by decreasing `Tb/K`. Toluene should now appear first, but a fresh export still starts with n-hexane.

| Sample | Compound | SMILES | Tb/K | Tc/K | Pc/bar |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | n-Hexane | `CCCCCC` | 344.807 | 503.943 | 30.9504 |
| 1 | Cyclohexane | `C1CCCCC1` | 353.231 | 559.774 | 40.6732 |
| 2 | Toluene | `Cc1ccccc1` | 390.552 | 597.392 | 41.7828 |
| 3 | Isooctane | `CC(C)CC(C)(C)C` | 369.116 | 542.477 | 26.6771 |

### B. Find the actual input failure

Import [diagnostics.txt](samples/diagnostics.txt), calculate with default settings and export both results and errors. The first file has five data rows; the second contains only `sample_id=3`. For normal boiling point analysis, also exclude the missing values for samples 1 and 4, and review the warning for sample 0 separately. See [Figure 2](#mg-status).

### C. Compare current and legacy assignments

Import [groups.txt](samples/groups.txt). Count with Current as in [Figure 3](#groups) and export. Switch to Legacy, count again and save separately. The first entry, acetic acid (`CC(=O)O`), has only `f_001=1` and `f_031=1` with Current. Legacy also counts `s_017=1`. This historical difference is preserved for replay. Do not mix the two sets of features.

<a id="interval"></a>

### D. Reproduce the Table 6 normal boiling point and interval

Import [tb_interval.txt](samples/tb_interval.txt), select **MG - Simultaneous**, check **Extended MG** and click **Calculate Properties**. Scroll right to `Tb_standard_error/K`. Export the CSV to compare the stored precision.

![Boiling point intervals: the first molecule has a standard error and both limits; the three cells for ethanol are blank](images/tb-interval.png)

*Figure 5. The first row is Partial because other properties such as flash point lack coefficients. The boiling point interval is still available. The display rounds values; the table below uses the CSV.*

| Input | Tb / K | Standard error / K | 95% confidence interval / K |
| --- | ---: | ---: | --- |
| `Cc1ccc2ccc3ccccc3c2c1` | 619.089 | 3.3238 | 612.5726 to 625.6064 |
| `CCO` | 323.381 | Blank | Blank; required groups are absent from Table 7 |

Using the covariance submatrix printed in Table 7 of Hukkerikar et al. gives 3.3238 K, compared with the reported standard error of 3.30 K. The reason for the difference is unresolved. See the [recalculation notes](GC_AUDIT.md).

<a id="extras"></a>

## 12. Optional tools

Use a source environment for these tasks. They are separate from the two desktop actions. Install format conversion support with `conda install -c conda-forge openbabel`. Work in a writable directory and choose fresh output names.

### Generate XYZ coordinates and Gaussian input

```python
from groupy.gp_convertor import Convertor
from groupy.gp_generator import Generator

xyz_ok = Convertor.smi_to_xyz("CCO", xyz_path="ethanol.xyz")
gjf_ok = Generator().smi_to_gjf("CCO", gjf_path="ethanol.gjf", chk_path="ethanol.chk")
print(xyz_ok, gjf_ok)
```

Both calls should return `True True` on success. Avoid parentheses in `.gjf` and `.chk` paths. Groupy writes the input and references the checkpoint path; it does not start Gaussian. Check coordinates, conformation, charge, multiplicity, method and requested resources before use.

### Convert a file or open a 3D viewer

After generating `ethanol.xyz`, confirm that Open Babel supports both formats (expect `True True`) before converting:

```powershell
python -c "from openbabel import pybel; print('xyz' in pybel.informats, 'mol2' in pybel.outformats)"
Groupy convert --input ethanol.xyz --from xyz --to mol2 --output ethanol.mol2
```

For a separate 3D viewer, run `python -m pip install -e ".[viewer]"` from the project root. In a graphical Python session, run `from groupy.gp_viewer import Viewer` followed by `Viewer().view_mol("CCO", mol_type="smi")`. ASE opens a separate window; this is distinct from the desktop app's 2D preview.

<a id="faq"></a>

## 13. Troubleshooting

| Symptom | First checks |
| --- | --- |
| Double-clicking does not launch the app | Extract everything into a new folder. Do not run inside the archive or mix versions of `_internal`. For source installs, run `Groupy-GUI --check`. |
| Missing command or PySide6 | Activate the installation environment and repeat the [installation steps](#install) from the project root. |
| Import fails | Check the extension, first worksheet, lowercase `smiles` header and CSV delimiter. Compare with [fuels.csv](samples/fuels.csv). |
| Invalid SMILES or Failed | Check blank lines, parentheses, ring numbers, case and separators. Disconnected components or incomplete first-order assignments can also fail. Do not remove charges or fragments blindly. |
| Correct preview, blank properties | Select the row, hover over the cell and inspect `property_notes`. A drawable molecule need not have coefficients for every property. |
| Cannot export or rows do not align | Close Excel if it has locked the file. Use a writable directory. Match `sample_id` to the input and check whether an older interface skipped blanks. |
| Open Babel imports but conversion fails | Reactivate the Conda environment where it was installed. Check both formats as above. Selecting the interpreter path alone may leave some format dependencies unloaded. |

<a id="compatibility"></a>

## 14. Migrating from older versions

- **Rows and columns:** `predict`, `count` and GUI imports keep missing entries. `Groupy calculate`, `Calculator.calculate_mols` and `load_smiles_file` by default skip them. For `CCO`, a blank line and `CCO`, that means three rows versus two. Normal count outputs have no `sample_id`.
- **Fingerprints and estimates:** Legacy corresponds to Groupy 3.0.0 commit `7bd1d68` for counting and fingerprints only. Current changed 56 of 386 archived rows across 27 columns. Recheck the original training data before switching. Low-level `count_a_mol` remains permissive by default, whereas Current `get_group_fingerprint` is strict by default. Built-in MG always uses Current. Keeping old column names does not restore old predictions.
- **Units and missing coefficients:** liquid molar volume in records now matches its cm³/mol label. Low-level `Calculator.molar_volume` returns L/mol. For ethanol with the Simultaneous fit the old table showed 0.057, the new one 56.9 cm³/mol. Recalculate rather than multiplying rounded old values by 1000. Missing coefficients no longer count as zero contributions.

The [3.0 manual](Groupy_manual.md) and its CSVs are historical. The [audit](GC_AUDIT.md) describes changes, limitations and migration evidence.

<a id="citation"></a>

## 15. Citation and reproducibility

Cite reference 1 for the software. When reporting MG estimates, also credit the method and parameters in references 2 and 3. This implementation uses the MG component and does not fill gaps with the atom connectivity index model.

1. R. Liu, L. Wang, X. Zhang, G. Li. [Groupy: An Open-Source Toolkit for Molecular Simulation and Property Calculation](https://doi.org/10.1002/jcc.27527). *Journal of Computational Chemistry* **46** (2025), e27527.
2. J. Marrero, R. Gani. [Group-contribution based estimation of pure component properties](https://www.sciencedirect.com/science/article/pii/S0378381201004319). *Fluid Phase Equilibria* **183–184** (2001), 183–208.
3. A. S. Hukkerikar et al. [Group-contribution+ (GC+) based estimation of properties of pure components: Improved property estimation and uncertainty analysis](https://doi.org/10.1016/j.fluid.2012.02.010). *Fluid Phase Equilibria* **321** (2012), 25–43.

Record the Groupy version or commit, RDKit version, inputs and preprocessing, model ID, fingerprint version, extended and hydrocarbon settings, and failure records. For comparisons also credit the [CritProp article](https://doi.org/10.1021/acs.jcim.3c00546), [dataset](https://doi.org/10.5281/zenodo.8072892) or [original fusion measurements](validation/README.md) as appropriate. Data licenses do not license the software. This checkout has no separate software license file; contact the maintainers for use and redistribution terms.
