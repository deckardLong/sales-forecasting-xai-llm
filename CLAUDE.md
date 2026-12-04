# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

End-to-end sales forecasting system with Explainable AI (XAI) and LLM-generated business insights, built on the Kaggle **Corporación Favorita Grocery Sales Forecasting** dataset. The project is at an early stage: only data ingestion (`src/favorita/data/`) and an EDA notebook exist so far; modeling, XAI and LLM components are not yet written.

## Environment & commands

- Virtualenv lives in `venv/` (Python 3.14, Windows). There is no global `python` on PATH — use `venv/Scripts/python.exe` (or activate with `venv\Scripts\Activate.ps1`).
- Package `favorita` is installed in editable mode from `src/` (setuptools, `pyproject.toml`). After adding dependencies: `venv/Scripts/python.exe -m pip install -e .`
- Run ingestion (from repo root, since config paths are relative): `venv/Scripts/python.exe -m favorita.data.ingest`
- No test suite, linter, or formatter is configured yet.

## Data pipeline

- `data/raw/` holds the original Kaggle CSVs (`train.csv` is ~125M rows). `data/raw` and `data/interim` are git-ignored.
- `favorita.data.ingest` converts raw CSVs → Parquet in `data/interim/`, driven by `configs/config.yaml`:
  - `train.csv` is read in chunks (`ingest.chunksize`), filtered to `ingest.start_date`/`end_date`, `id` dropped, and written as `data/interim/train/part_NNN.parquet`. **Part numbers are the source chunk index**, so early parts are missing when chunks fall entirely before `start_date` (currently files start at `part_013`) — this is expected, not data loss. Read the whole directory with `pd.read_parquet(INTERIM / "train")`.
  - Small tables (`test`, `stores`, `items`, `transactions`, `oil`, `holidays_events`) become single Parquet files. Their dtypes and date columns are declared in `favorita.data.schema.SMALL_TABLES`; add new tables there rather than in `ingest.py`.
  - `onpromotion` is normalized to `int8`: 1 = promo, 0 = no promo, **-1 = unknown** (raw value missing). Don't treat -1 as a boolean.
- Planned output dirs from config: `data/processed`, `data/figures`.

## Conventions

- All paths and parameters come from `configs/config.yaml`; notebooks resolve them relative to `ROOT = Path.cwd().parent` (notebooks run from `notebooks/`).
- Plots use the shared style `configs/favorita.mplstyle` via `plt.style.use(...)`.
- Validation setup (in config): forecast horizon of 16 days with backtest fold cutoffs `2017-07-30`, `2017-07-23`, `2017-07-16` — use these for any model evaluation.
- Code comments and print messages are partly in Vietnamese; keep that consistent with surrounding code.
