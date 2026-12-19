# Run the research pipeline on Kaggle

`kaggle_phase3.ipynb` is the notebook entry point. It clones this repository,
installs the project dependencies, and runs the existing pipeline in order:

1. Phase 1 uses bundled June–November symbol/archive metadata, then downloads and validates Binance USD-M 1-minute archives.
2. Phase 2 prepares the candles, development/holdout manifests, and features.
3. Phase 3 performs expanding walk-forward development research, freezes the
   development winner, then opens the November holdout once.

## Kaggle setup

- Enable Internet in the notebook settings. The source code and small metadata
  snapshots are on GitHub; Phase 1 downloads the actual market ZIPs and
  checksums from Binance Data Vision. It does not call the live Binance Futures
  REST API or list the archive index at startup.
- Use a high-memory runtime if Kaggle offers one for the account. The runner
  monitors container memory when available (otherwise the notebook kernel and
  pipeline process RSS) and sends SIGTERM at 90% of the effective memory limit
  (18 GiB by default when the limit is 20 GiB). It detects a lower runtime
  limit and uses that instead. Phase 1 and Phase 2 can be restarted; Phase 3
  writes durable fold and search checkpoints under `reports/phase3/`.
- The current estimators are CPU-only and the validated Phase 3 config fixes
  estimator parallelism at one job for bounded, reproducible memory use. A GPU
  accelerator will not speed up this repository version.
- The run can take longer than one Kaggle session. If that happens, save the
  notebook output as a Kaggle Dataset. In a new session, mount it, set
  `RESUME_FROM` in the first notebook cell to the saved `bot/` directory, and
  rerun. The notebook copies `data/`, `reports/`, and `artifacts/` into the
  fresh clone; progress databases and Parquet caches are needed to resume
  efficiently.

The runner checks the two configured average-daily-net-ROI thresholds and the
frozen model SHA-256 against the one-use holdout record. Only a valid `ACCEPTED`
summary exports `phase3_accepted_model.joblib` and
`phase3_model_bundle.zip` under `/kaggle/working/phase3_download/`. If either
gate fails, no model download is produced. A holdout failure cannot be tuned
away; it requires a fresh unseen test period.

Run the script directly from a Kaggle notebook cell with:

```bash
python /kaggle/working/bot/kaggle_run.py \
  --root /kaggle/working/bot \
  --phase all \
  --memory-limit-gib 20 \
  --phase1-concurrency 2
```

To resume only a stage after checking its saved inputs, pass `--phase phase1`,
`--phase phase2`, or `--phase phase3`. The default is `all`.
