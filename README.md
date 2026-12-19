# Binance Futures Research Pipeline

This repository contains the Phase 1 market data preparation, Phase 2 feature pipeline, and Phase 3 walk-forward model search for Binance USD-M futures.

## Project files

- `phase1_binance.py` uses the bundled symbol/archive metadata and downloads and validates historical market data.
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

## Kaggle

Open [`kaggle_phase3.ipynb`](kaggle_phase3.ipynb) in Kaggle with Internet enabled. Phase 1 metadata is bundled, and only the historical ZIP/checksum downloads need Binance Data Vision access. The notebook runs Phase 1 acquisition, Phase 2 preparation, and the checkpointed Phase 3 walk-forward search. The RSS guard stops a stage at 90% of the configured memory limit, and a downloadable model bundle appears only after both configured acceptance gates pass. See [`KAGGLE.md`](KAGGLE.md) for memory, resume, and output details.
