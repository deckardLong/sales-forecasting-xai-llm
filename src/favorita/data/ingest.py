from pathlib import Path
import pandas as pd
import yaml
from favorita.data.schema import SMALL_TABLES, TRAIN_DTYPES

PROMO_MAP = {
    True: 1,
    False: 0,
    "True": 1,
    "False": 0,
}

def _clean_promo(s: pd.Series) -> pd.Series:
    return s.map(PROMO_MAP).fillna(-1).astype("int8")   # -1 = unknown and 0 = no promotion

def ingest_train(raw_path: Path, out_dir: Path, start_date: str, end_date: str | None, chunksize: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0   # number of samples in train data
    reader = pd.read_csv(raw_path, dtype=TRAIN_DTYPES, parse_dates=["date"], chunksize=chunksize)

    for i, chunk in enumerate(reader):
        chunk = chunk[chunk["date"] >= start_date]
        if end_date:
            chunk = chunk[chunk["date"] <= end_date]
        if chunk.empty:
            continue
        chunk = chunk.drop(columns="id").assign(onpromotion=_clean_promo(chunk["onpromotion"]))
        chunk.to_parquet(out_dir / f"part_{i:03d}.parquet", index=False)
        total += len(chunk)
    return total

def ingest_small_tables(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}

    for name, (dtypes, date_cols) in SMALL_TABLES.items():
        df = pd.read_csv(raw_dir / f"{name}.csv", dtype=dtypes, parse_dates=date_cols)
        if "onpromotion" in df.columns:
            df["onpromotion"] = _clean_promo(df["onpromotion"])
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        counts[name] = len(df)
    return counts

def main(config_path: str = "configs/config.yaml") -> None:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw, out = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["interim"])
    ic = cfg["ingest"]

    n = ingest_train(raw / "train.csv", out / "train",
                     ic["start_date"], ic["end_date"], ic["chunksize"])
    print(f"train: {n:,} dòng")
    for name, rows in ingest_small_tables(raw, out).items():
        print(f"{name}: {rows:,} dòng")

if __name__ == "__main__":
    main()

    