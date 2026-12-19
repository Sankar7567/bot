# Run the research pipeline on Kaggle (Multi-GPU + Multi-CPU)

`kaggle_phase3.ipynb` is the notebook entry point. It clones this repository,
installs dependencies (including CUDA-enabled `xgboost>=3,<4`), auto-detects all
available CPUs, GPUs, RAM, and disk, and runs the pipeline in order:

1. **Phase 1** downloads Binance USD-M 1-minute archives concurrently (auto-scaled)
   and converts verified ZIPs to Parquet in parallel across CPU workers.
2. **Phase 2** prepares candles, development/holdout manifests, and features in
   parallel across independent symbols while preserving exact month-to-month
   rolling carry.
3. **Phase 3** pre-builds shared development fold caches in parallel (cleaning up
   redundant symbol fragments on Kaggle to stay within the 57.6 GiB disk limit),
   then schedules independent `(candidate, fold)` development experiments across
   **both T4 GPUs** (XGBoost `hist` CUDA on `cuda:0` and `cuda:1`) and **CPU
   workers** (RandomForest and baseline) concurrently. The November holdout is
   opened **once**, strictly sequentially, only after a development-passing ML
   candidate is frozen.

## Kaggle setup

- Select **Accelerator: GPU T4 x2** and enable **Internet** in notebook settings.
- The runner auto-detects container/system RAM and applies a 90% memory guard
  (e.g., ~27 GiB on a 30 GiB Kaggle runtime). Pass `--memory-limit-gib` only if
  you want to impose a tighter cap.
- Thread counts (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`) are coordinated dynamically per worker to avoid nested
  oversubscription.
- Background telemetry logs CPU%, GPU 0/1 utilization & VRAM, RAM, and free disk
  to `reports/kaggle_telemetry.jsonl` and `reports/kaggle_session_summary.json`.
- On interruption or completion, `session_checkpoints.zip` (configs, metrics,
  logs, telemetry, and trial CSVs) is exported under
  `/kaggle/working/phase3_download/`. **Unaccepted models are never exported.**
- To resume across sessions, save `/kaggle/working/bot` as a Kaggle Dataset,
  mount it, set `RESUME_FROM` in the first notebook cell, and rerun.

## Direct commands

Run the full auto-tuned pipeline:

```bash
python /kaggle/working/bot/kaggle_run.py \
  --root /kaggle/working/bot \
  --phase all \
  --max-runtime-hours 11.5
```

Resume a single stage: `--phase phase1`, `--phase phase2`, or `--phase phase3`.

Override worker/GPU allocation if needed:

```bash
python /kaggle/working/bot/kaggle_run.py \
  --root /kaggle/working/bot \
  --phase phase3 \
  --gpus 0,1 \
  --phase3-workers 4 \
  --max-runtime-hours 11.5
```

Run the benchmark suite on Kaggle to record verified before/after metrics:

```bash
python /kaggle/working/bot/kaggle_benchmark.py --root /kaggle/working/bot
```

Reports are written to `reports/benchmark/benchmark_results.json` and
`reports/benchmark/benchmark_report.md`.
