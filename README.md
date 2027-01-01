# Battery Feature Lab

[![Version](https://img.shields.io/badge/version-0.15.6-2563eb)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MPL--2.0-16a34a)](LICENSE)

Battery Feature Lab (BFL) is a Python framework for the analysis of battery time-series
measurements and electrochemical impedance spectroscopy (EIS) data. It represents measurement
conditions (Operation), observed and model-derived responses (Response), and changes across
observations that meet explicit comparability criteria (Evolution).

The framework produces machine-readable analysis records with traceable source references,
processing provenance, method configurations, quality diagnostics, and interpretation limits.
Time-series and EIS measurements are processed through distinct analysis interfaces and output
schemas. For EIS, the framework retains measured spectra, evaluates linear Kramers–Kronig
consistency, and estimates equivalent-circuit parameters with explicit convergence diagnostics.
Parameter uncertainty, stability, and identifiability remain unassessed in the current release;
numerical fit quality alone does not establish a physical interpretation.

Outputs are provided as JSON and Parquet for downstream analytical workflows and
evidence-informed data reuse.

## How BFL is organised

BFL analyses measurements along three complementary, capability-gated dimensions. This diagram
shows conceptual and data dependencies, not the compiler's execution order or a requirement that
every dimension produce an applicable result. Metadata provides context, while evidence and
validation make each result traceable and define its interpretation limits.

![Battery Feature Lab organisation diagram](docs/assets/bfl-organisation.svg)

The editable [Mermaid source](docs/assets/bfl-organisation.mmd) is retained alongside the static
SVG.

Raw files are standardized by Battery Data Steward (BDS). Existing formal Battery Data Format
(BDF) artifacts may instead use the optional `batterydf` adapter. Both routes produce the same
internal quantity names and retain their provider-native report; neither route silently falls back
to the other after a provider error.

The BDS handoff requires evidence that current is charge-positive: the source convention (BDS adapter, mapping
profile or status column), or BDS's adjacent-pair check finding, with high confidence, that the voltage moves with
the current. A check that finds the voltage moving against the current refuses the handoff
(`current-sign-contradicted`); without either evidence it is refused as `current-sign-unverified`. Then review the
source convention and supply a verified charge-positive BDF artifact.

## BDS distribution migration

The source dependency now uses `battery-data-steward>=0.7.19,<0.8`; `uv.lock`
pins BDS 0.7.19 and records the wheel hash. BDS 0.7.0 renamed its Python package
from `battery_data_standard` to `battery_data_steward` and no longer ships the old one;
BFL imports the new package. Earlier BFL releases pinned BDS 0.6.x (BFL 0.9.0), 0.5.x
(0.8.0) and 0.4.x (0.7.1, the first to use the renamed distribution); releases before
0.7.1 used the retired `battery-data-standard` distribution.

Use a **fresh virtual environment** when upgrading from a BFL release that depends on
`battery-data-standard`. That retired distribution and `battery-data-steward` both
install the `bds` module, so BFL refuses to run while `battery-data-standard` is
installed. Recreate the environment; uninstalling only one can remove shared files.

`import bds`, `--input-adapter bds` and the conversion report filenames are unchanged.
Reports record the installed distribution and version, and the `export_format`
identifier BDS writes (`battery-data-steward-export-v1` from BDS 0.7.0). Historical
example outputs retain their original provider identity.
See [migration validation](docs/bds-migration.md) for the compatibility evidence.

## Quick start

BFL 0.15.6 reads tester impedance exports, such as Zahner and Metrohm Autolab files, through the columns BDS 0.7.19 identifies.
BFL 0.15.5 cuts a recording without step numbers the same way in `bfl.identify()` and in the analysis.
BFL 0.15.4 uses nominal capacity when supplied to identify low-rate runs at C/20 or slower (up to 0.0525 C).
BFL 0.15.3 uses tester step labels and end reasons from BDS 0.7.17 to identify short CC-CV holds and partial discharges.

Battery Feature Lab 0.15.6 supports Python 3.11 and 3.12.

```console
python -m pip install "battery-feature-lab==0.15.6"
```

For EIS analysis, install the optional providers:

```console
python -m pip install "battery-feature-lab[eis]==0.15.6"
```

Analyze a raw cycler export:

```python
import bfl

result = bfl.analyze(
    "cell.xlsx",
    output_dir="bfl_outputs/cell",
    input_adapter="bds",
    nominal_capacity_ah=None,
    temperature_column=None,
)

for path in result.files:
    print(path)
```

Equivalent CLI:

```console
bfl analyze cell.xlsx --output-dir bfl_outputs/cell --input-adapter bds
```

For native formal-BDF input, install `"battery-feature-lab[bdf]==0.15.6"` and use
`input_adapter="bdf"`. The optional OpenAI notebook client is available through
`"battery-feature-lab[ai]==0.15.6"`.

### Identify experiment steps without running a full analysis

`bfl.identify(frame)` reads a BDS time series and returns the programme segments, their
source rows and the basis for the boundaries. Use `bfl.identify_steps` for step proposals
and `bfl.detect_tests` for evidence under a chosen detector policy. The
[API examples](docs/api.md#programme-identification) cover standalone and full analysis.

## Output contract

Each successful run returns six artifacts. BDS may also write a duplicate conversion report beside
the Parquet file. BFL verifies that copy and removes it when a replacement run has none. Reruns
stage and validate the new files before replacing the previous output. Use a separate directory
for each concurrent writer. The provider report filename depends on the selected input adapter.

```text
normalized_data.bdf.parquet
bds_conversion_report.json       # BDS input
# or bdf_validation_report.json  # formal-BDF input
analysis_metadata.json
analysis_results.json
analysis_evidence.json
analysis_validation.json
```

Start with `analysis_results.json`. It is a compact index over Operation, Response, and Evolution.
Resolve a `record_id` in `analysis_evidence.json` only when source intervals, full series, method
parameters, references, or detailed quality evidence are needed.

Serialized provenance uses portable artifact filenames plus SHA-256 digests. Host-local absolute
paths are never written to the public JSON contract; `configuration.output_dir` is represented as
`.`. The `AnalysisResult` Python object still returns the actual runtime paths.

```python
import json
from pathlib import Path

root = Path("bfl_outputs/cell")
summary = json.loads((root / "analysis_results.json").read_text(encoding="utf-8"))
evidence = json.loads((root / "analysis_evidence.json").read_text(encoding="utf-8"))

record_id = summary["dimensions"]["operation"][0]["record_id"]
record = next(item for item in evidence["records"] if item["record_id"] == record_id)
```

## Progressive capability

BFL does not require every dataset to contain every battery channel.

| Available measurements | Analysis that can be added |
|---|---|
| time + current | phase, current-shape mode, duration-weighted current exposure, Ah throughput, current-squared exposure |
| + voltage | power and energy, current-step response, paired capacity profiles, per-segment capacity–voltage curves with a stated error bound, eligible pulse and cycle analyses |
| + temperature | thermal envelope, rest temperature response, temperature comparability gates |
| + wall clock | wall-clock time that the test clock did not count inside each rest (for example, a suspended test) |
| + source accumulators | per-segment reconciliation of the integrated current and power with the cycler's own capacity and energy counters |
| + trustworthy cycle identity | structurally gated cycle summaries and comparable-capacity evolution |
| + nominal/reference capacity | C-rate and grounded SOC-dependent provider paths where other gates also pass |

Incremental capacity (ICA) and differential voltage (DVA) are off by default.
Request either or both with `run_ica=True` and `run_dva=True` in Python or `--ica` and
`--dva` on the CLI. See [eligibility and limitations](docs/api.md#optional-ica-and-dva).

Missing optional channels produce explicit `not_computable` metrics and `not_invoked` provider calls.
BFL never creates a voltage channel, assumes a sampling rate, or promotes a filename token into cell
metadata.

## Scientific boundaries

- Waveform mode labels are limited to `constant_current_like`, `constant_voltage_like`, `dynamic_current`, and
  `unmatched`. BFL does not infer a named protocol. Pulse and GITT tests are found from the data in
  `operation.pulse_block` and `operation.gitt` (no fixed pulse duration), not from a segment label.
- Pulse analysis records, for every charge and discharge pulse, the DC resistance 0.1 s after the step began
  (`response.pulse_dc_resistance`): voltage and current interpolated at 0.1 s against the rest baseline. BFL fits
  no equivalent circuit (no `R0`, RC branches or time constants) and builds no open-circuit-voltage curve against
  state of charge.
- Relaxation checkpoints are terminal-voltage recovery, not equilibrium OCV.
- A capacity-aligned coordinate is not SOC unless an explicit reference establishes it.
- Capacity evolution requires source or joined cycle identity, structural completeness, and a
  comparable operation signature. A short test does not support ageing or lifetime claims.
- Metadata fields remain unknown when neither the preprocessing provider nor the caller supplies
  them.

## Documentation

### EIS

Install `battery-feature-lab[eis]==0.15.6` and use
`bfl.analyze_eis()` or
`bfl analyze-eis`. The independent EIS path combines BDS-backed intake,
explicit spectrum grouping, measurement conditions, Lin-KK consistency checks,
`eisfit 0.2.0` circuit fitting and condition-gated comparisons. It retains
source rows, conversion operations, provider failures and interpretation
limits in a modality-specific six-artifact contract. `bfl.analyze_eis_time_domain()`
first computes the spectra from time-domain current and voltage records of a
multisine or single-sine excitation, then runs the same analysis on them.

BFL 0.15.2 accepts temperatures that vary across points in a spectrum. It
records the median, minimum, maximum, count and source column. A declared
temperature takes precedence. Otherwise, comparisons use the median. Use
spectrum identifiers or grouping columns to keep separate sweeps distinct.

See [EIS analysis and evidence](docs/eis.md) for the input declarations,
comparison policy, dependency compatibility and output schemas.

- [Documentation home](docs/index.md)
- [Core architecture](docs/architecture.md)
- [API reference](docs/api.md)

Two worked examples are indexed in [`examples/README.md`](examples/README.md):

- [`examples/BFL_Catenaro_Onori_example.ipynb`](examples/BFL_Catenaro_Onori_example.ipynb) analyses a
  time-series workbook. Follow the
  [download and checksum instructions](examples/data/Catenaro_Onori_2021/README.md); derived JSON is
  under `examples/outputs/Catenaro_Onori_2021/`.
- [`examples/BFL_Zhang_2020_EIS_example.ipynb`](examples/BFL_Zhang_2020_EIS_example.ipynb) screens
  261 impedance spectra from one ageing coin cell, then fits and compares six of them. Follow the
  [download and checksum instructions](examples/data/Zhang_2020/README.md); derived JSON is under
  `examples/outputs/Zhang_2020/`.

Source data comes from the cited CC BY 4.0 datasets and is intentionally not tracked here, nor are
normalized time-series or spectrum arrays.

## Development

```console
git clone https://github.com/shiyunliu-battery/Battery-Feature-Lab.git
cd Battery-Feature-Lab
uv sync --python 3.12 --extra dev --extra ai --extra eis
uv run ruff check .
uv run pytest -q
```

Real-data validation instructions are kept in
[`tests/data/real/README.md`](tests/data/real/README.md).

`main` is the only branch. To release, update the version in `pyproject.toml`,
`CITATION.cff` and the documentation, add a `## <version>` section to `CHANGELOG.md`,
run `uv lock` and `uv sync` so the installed metadata matches, push `main`, and after CI
passes push the tag `v<version>`. The tag publishes to PyPI and creates a GitHub release
whose notes are that changelog section.

## Citation

If Battery Feature Lab supports your work, please cite the software:

```bibtex
@software{liu_2026_battery_feature_lab,
  author  = {Liu, Shiyun},
  title   = {Battery Feature Lab},
  year    = {2026},
  version = {0.15.6},
  url     = {https://github.com/shiyunliu-battery/Battery-Feature-Lab},
  license = {MPL-2.0}
}
```

GitHub can also generate citation formats from [`CITATION.cff`](CITATION.cff). The example datasets
remain separately licensed under CC BY 4.0 and must retain their original citation and attribution:
[Catenaro–Onori](examples/data/Catenaro_Onori_2021/README.md) and
[Zhang et al.](examples/data/Zhang_2020/README.md).
