# Binance Futures Research Pipeline

This repository contains the Phase 1 market data preparation, Phase 2 feature pipeline, and Phase 3 walk-forward model search for Binance USD-M futures.

## Project files

- `phase1_binance.py` downloads and validates historical market data.
- `phase2_prepare.py` prepares development and held-out datasets.
- `phase3/` and `phase3_research.py` implement candidate evaluation and continuous search.
- `phase3_config.json` contains the research and resource configuration.
- `tests/` contains the project test suite.

## Setup

Create a Python virtual environment, then install `requirements.txt`. Install `requirements-dev.txt` to run the development test suite.

The Phase 3 persistent runner uses the configured `phase3_config.json` and stores its checkpoints and logs under `reports/phase3/`:

```bash
./run_phase3_overnight.sh
./run_phase3_overnight.sh --status
./run_phase3_overnight.sh --stop
```

Market data under `data/` and generated artifacts under `reports/` are local runtime files and are intentionally excluded from Git.
