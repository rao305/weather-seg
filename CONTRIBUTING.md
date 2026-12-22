# Contributing

Thanks for your interest in weather-seg.

## Setup

Follow [Full Technical Report & Training Guide](docs/report.md#reproduce-locally) to create the virtual environment.

## Checks

Run these before opening a pull request; CI runs the same commands:

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
```

## Guidelines

- The evaluation protocol and gates in [docs/protocol.md](docs/protocol.md) are frozen. If a change affects datasets, splits, inference settings, or gates, record it there with a date and reason.
- Report numbers from result files, and state any subset (for example the n=100 sweep) next to the numbers.
- Keep the README tables, figures, and `viewer/data/results.json` consistent. Regenerate figures with `scripts/generate_charts.py`.
- Do not commit datasets, checkpoints, or ONNX files.
- Open an issue first for larger changes, then a focused pull request.
