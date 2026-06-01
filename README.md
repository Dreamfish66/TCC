# Anonymous PACE Simulation Framework

This repository contains a compact, anonymized simulation framework for
dynamic service activation over capacity-constrained network paths. It keeps
the reusable experimental system and removes manuscript-specific material,
review notes, generated figures, and one-script-per-figure plotting code.

The code models:

- time-varying network links with virtual queue backlogs;
- mobile users with heterogeneous demand and service preferences;
- candidate service instances mapped to multi-hop paths;
- preference projection with optional local noise;
- localized activation selection and externality-aware charges;
- baseline policies for oracle selection, geography-based activation, and a
  no-congestion ablation;
- common metrics such as social welfare, queue backlog, payoff violation,
  active service count, and served user ratio.

## Repository Layout

```text
.
|-- src/pace_sim/          # Reusable simulation package
|-- scripts/               # Command-line experiment entry points
|-- docs/                  # Short model notes
|-- requirements.txt       # Minimal runtime dependencies
`-- pyproject.toml         # Editable package metadata
```

## Quick Start

Create an isolated environment and install the package:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Run the default simulation:

```powershell
python .\scripts\run_experiment.py
```

Run a smaller smoke test:

```powershell
python .\scripts\run_experiment.py --slots 20 --users 80 --seed 3 --no-plots
```

Generated outputs are written to `results/`:

- `slot_metrics.csv`: per-slot metrics for each mechanism;
- `summary.csv`: aggregate metrics grouped by mechanism;
- `metrics.png`: a compact overview plot, unless `--no-plots` is used.

## Mechanisms

The command-line driver supports the following mechanism names:

- `pace`: preference projection plus localized activation and externality
  charges;
- `oracle`: exact subset activation for small service sets, used as a generic
  upper-bound baseline;
- `geo`: geography-based grouping with localized activation;
- `no_congestion`: ablation that ignores virtual queue prices during selection.

Example:

```powershell
python .\scripts\run_experiment.py --mechanisms pace oracle geo --slots 100
```

## Anonymization Notes

This repository intentionally avoids author names, institution names,
manuscript source files, old internal mechanism names, generated paper figures,
and reviewer-specific assets. Method names are limited to generic experiment
labels used by the simulator.
