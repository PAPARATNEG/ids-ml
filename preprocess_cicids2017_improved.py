#!/usr/bin/env python3
"""Воспроизводимая предобработка пяти дневных CSV-файлов CICIDS2017_improved.

Скрипт читает большие файлы порциями и сохраняет train.csv, valid.csv, test.csv
с числовыми признаками и бинарной меткой, а также отчёт о предобработке.

По умолчанию записи Attempted исключаются. Параметр допускает классы benign и attack.
IP-адреса, порты, даты, идентификаторы, Label и Attempted Category исключены из признаков.
Строки с нечисловыми или бесконечными признаками удаляются.
По умолчанию каждый Flow ID закрепляется за одной выборкой. Параметр --split-by day
разводит дни по выборкам и исключает повторяющиеся строки из последующих выборок.
Одинаковые векторы признаков с одной меткой удаляются. Для отдельной проверки
можно сохранить их через --keep-duplicates.
Преобразования и отбор признаков обучают на тренировочной выборке в scikit-learn Pipeline.

Нужны Python 3.9 или новее, pandas и NumPy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")
EXCLUDE_FROM_FEATURES = {
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Timestamp",
    "Label",
    "Attempted Category",
}
SPLIT_NAMES = ("train", "valid", "test")
DAY_SPLITS = dict(zip(DAYS, ("train", "train", "train", "valid", "test")))
TEST_ANNOTATIONS = "test_annotations.csv"
OUTPUT_NAMES = (
    "train.csv",
    "valid.csv",
    "test.csv",
    "report.json",
    "features.json",
    "requirements.txt",
)


def as_jsonable_counter(counts):
    return {
        str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))
    }


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_headers(paths):
    headers = {}
    for path in paths:
        header = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate column names in {path.name}")
        headers[path.name] = header
    first = headers[paths[0].name]
    for path in paths[1:]:
        if headers[path.name] != first:
            missing = set(first) - set(headers[path.name])
            extra = set(headers[path.name]) - set(first)
            raise ValueError(
                f"Columns differ in {path.name}: missing={missing}, extra={extra}; column order must also match."
            )
    for col in ("Label", "Flow ID", "Attempted Category"):
        if col not in first:
            raise ValueError(f"Missing required column: {col}")
    features = [c for c in first if c not in EXCLUDE_FROM_FEATURES]
    if not features or "Protocol" not in features:
        raise ValueError("Unexpected schema: no numeric flow features / Protocol.")
    return first, features


def split_flow_ids(
    flow_ids: pd.Series, train: float, valid: float, seed: int
) -> np.ndarray:
    """Детерминированное разбиение по Flow ID для фиксированной версии pandas.

    Исходные данные повторно используют id строк в разных днях, поэтому берём Flow ID.
    Одинаковые строки Flow ID попадают в одну выборку при обработке разных файлов.
    """
    names = flow_ids.fillna("").astype(str)
    hashes = pd.util.hash_pandas_object(names, index=False).to_numpy(dtype=np.uint64)
    bits = hashes ^ np.uint64(seed)
    uniform = bits % np.uint64(1_000_000)
    train_limit = round(train * 1_000_000)
    valid_limit = round((train + valid) * 1_000_000)
    result = np.full(len(flow_ids), "test", dtype="<U5")
    result[uniform < valid_limit] = "valid"
    result[uniform < train_limit] = "train"
    return result


def label_to_binary(labels: pd.Series, attempted_policy: str):
    labels = labels.astype("string").str.strip()
    invalid = labels.isna() | labels.eq("").fillna(True)
    attempted = labels.str.contains("Attempted", case=False, regex=False, na=False)
    benign = labels.str.upper().eq("BENIGN").fillna(False)
    target = np.ones(len(labels), dtype=np.int8)
    target[np.asarray(benign)] = 0
    if attempted_policy == "benign":
        target[np.asarray(attempted)] = 0
    elif attempted_policy == "exclude":
        invalid = invalid | attempted
    elif attempted_policy != "attack":
        raise ValueError(f"Unknown attempted_policy={attempted_policy}")
    return labels, attempted.to_numpy(dtype=bool), invalid.to_numpy(dtype=bool), target


def model_feature_signatures(numeric):
    values = numeric.astype("float32")
    # Модель получает одно и то же значение для +0 и -0.
    values = values.mask(values == 0, np.float32(0))
    return pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)


class DayOverlapAudit:
    def __init__(self):
        self.flow_ids = {split: set() for split in SPLIT_NAMES}
        self.features = {split: set() for split in SPLIT_NAMES}
        self.stats = {split: Counter() for split in SPLIT_NAMES}

    def keep(self, split, flow_ids, numeric):
        ids = flow_ids.astype("string").fillna("").str.strip().tolist()
        signatures = model_feature_signatures(numeric).tolist()
        id_matches = np.zeros(len(ids), dtype=bool)
        feature_matches = np.zeros(len(ids), dtype=bool)
        for earlier in SPLIT_NAMES[:SPLIT_NAMES.index(split)]:
            earlier_ids = self.flow_ids[earlier]
            earlier_features = self.features[earlier]
            id_matches |= np.fromiter((key != "" and key in earlier_ids for key in ids),
                                      dtype=bool, count=len(ids))
            feature_matches |= np.fromiter((key in earlier_features for key in signatures),
                                           dtype=bool, count=len(ids))
        duplicate = id_matches | feature_matches
        self.stats[split].update({
            "eligible_rows": len(ids),
            "missing_flow_id_rows": ids.count(""),
            "earlier_flow_id_match_rows": int(id_matches.sum()),
            "earlier_feature_match_rows": int(feature_matches.sum()),
            "both_matches_rows": int((id_matches & feature_matches).sum()),
            "cross_split_removed_rows": int(duplicate.sum()),
        })
        # Учитываем пригодные строки до фильтрации, чтобы исключённая строка
        # могла объяснить удаление совпадающей строки из последующей выборки.
        self.flow_ids[split].update(key for key in ids if key)
        self.features[split].update(signatures)
        return ~duplicate

    def report(self):
        pairs = {}
        for position, left in enumerate(SPLIT_NAMES):
            for right in SPLIT_NAMES[position + 1:]:
                pairs[f"{left}_{right}"] = {
                    "shared_unique_flow_ids": len(self.flow_ids[left] & self.flow_ids[right]),
                    "shared_unique_feature_signatures": len(self.features[left] & self.features[right]),
                }
        return {"scope": "After label and finite filtering, before duplicate removal",
                "rule": "Remove later rows matching any earlier eligible Flow ID or float32 feature vector",
                "feature_signature": "64-bit hash of ordered float32 features, without target",
                "pairs_before_filtering": pairs,
                "by_split": {split: dict(stats) for split, stats in self.stats.items()}}


def run(args):
    paths = [args.input_dir / f"{d}.csv" for d in DAYS]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing files: " + ", ".join(missing))
    day_split = args.split_by == "day"
    if not day_split and (
        args.train_share <= 0
        or args.valid_share <= 0
        or args.train_share + args.valid_share >= 1
    ):
        raise ValueError("Shares must satisfy 0 < train, valid and train+valid < 1.")
    if args.seed < 0 or args.seed > 2**64 - 1:
        raise ValueError("Seed must be an integer in [0, 2^64-1].")

    _, feature_cols = required_headers(paths)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in (*OUTPUT_NAMES, TEST_ANNOTATIONS):
        if name == TEST_ANNOTATIONS and (args.output_dir / name).exists() and not day_split:
            raise FileExistsError("Choose a separate output directory for the Flow ID split")
        if (args.output_dir / name).exists() and not args.overwrite:
            raise FileExistsError(
                f"{args.output_dir / name} exists. Choose a new directory or --overwrite."
            )

    # Преобразования признаков обучают только на тренировочной выборке.
    report = {
        "dataset": "CICIDS2017_improved (user-provided weekday CSV files)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {
            "attempted_policy": args.attempted,
            "keep_duplicates": args.keep_duplicates,
            "split_method": "stable hash of Flow ID (grouped, not scenario-isolated)",
            "train_share_requested": args.train_share,
            "valid_share_requested": args.valid_share,
            "test_share_requested": 1.0 - args.train_share - args.valid_share,
            "seed": args.seed,
            "chunksize": args.chunksize,
            "max_rows_per_file": args.max_rows_per_file,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "notes": [
            "This is a binary first-pass benchmark, not an independent evaluation on unseen attack scenarios.",
            "Flow ID grouping and deduplication mitigate some leakage; related sessions, days and attack scenarios can still overlap.",
            "Classification latency does not include PCAP capture, flow assembly, or feature computation.",
            "Normalize/scale/feature-select only on train using an ML Pipeline; apply fitted transformer to valid/test.",
            "A future real-time IDS must reproduce the exact retained flow features and their units.",
            "Input records are processed Monday-Friday in this fixed order.",
        ],
        "excluded_input_columns": sorted(EXCLUDE_FROM_FEATURES),
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "files": {},
        "totals": Counter(),
        "label_counts_raw": Counter(),
        "attempted_labels_raw": Counter(),
        "target_counts": {split: Counter() for split in SPLIT_NAMES},
        "splits": {split: Counter() for split in SPLIT_NAMES},
        "nonfinite_per_feature": Counter(),
    }
    overlap = DayOverlapAudit() if day_split else None
    labels_written = {split: Counter() for split in SPLIT_NAMES}
    annotation_path = args.output_dir / TEST_ANNOTATIONS
    if day_split:
        params = report["parameters"]
        params["split_method"] = "whole weekdays"
        params["day_to_split"] = DAY_SPLITS
        for key in ("train_share_requested", "valid_share_requested", "test_share_requested", "seed"):
            del params[key]
        report["notes"][:2] = [
            "Train: Monday to Wednesday; validation: Thursday; holdout: Friday.",
            "Later splits exclude earlier Flow IDs and model-visible feature matches. Near-duplicates can remain.",
        ]
    # Ищем точные дубликаты по признакам и метке во всех порциях.
    # 64-битные хеши могут совпасть, что важно учесть при строгой проверке.
    seen = set()
    observed_min = {c: math.inf for c in feature_cols}
    observed_max = {c: -math.inf for c in feature_cols}
    written = {name: False for name in SPLIT_NAMES}
    for day, path in zip(DAYS, paths):
        file_stats = Counter()
        report["files"][path.name] = file_stats
        consumed = 0
        reader = pd.read_csv(
            path,
            chunksize=args.chunksize,
            low_memory=False,
            encoding="utf-8-sig",
            on_bad_lines="error",
        )
        for chunk in reader:
            if args.max_rows_per_file:
                remaining = args.max_rows_per_file - consumed
                if remaining <= 0:
                    break
                chunk = chunk.iloc[:remaining].copy()
            consumed += len(chunk)
            file_stats["raw_rows"] += len(chunk)
            report["totals"]["raw_rows"] += len(chunk)
            raw_counts = (
                chunk["Label"].astype("string").str.strip().value_counts(dropna=False)
            )
            report["label_counts_raw"].update(
                {str(k): int(v) for k, v in raw_counts.items()}
            )

            original_labels, attempted, excluded, targets = label_to_binary(
                chunk["Label"], args.attempted
            )
            attempted_count = int(attempted.sum())
            file_stats["attempted_rows"] += attempted_count
            report["totals"]["attempted_rows"] += attempted_count
            attempted_counts = original_labels.loc[attempted].value_counts()
            report["attempted_labels_raw"].update(
                {str(k): int(v) for k, v in attempted_counts.items()}
            )
            removed_by_policy = int(excluded.sum())
            file_stats["excluded_by_label_policy"] += removed_by_policy
            report["totals"]["excluded_by_label_policy"] += removed_by_policy
            chunk = chunk.loc[~excluded].copy()
            targets = targets[~excluded]
            if chunk.empty:
                continue

            # Используем один числовой тип для всех дней и порций.
            # Представления одного числа в int64 и float64 должны получать
            # одинаковую сигнатуру при поиске дубликатов.
            numeric = (
                chunk[feature_cols]
                .apply(pd.to_numeric, errors="coerce")
                .astype("float64")
            )
            arr = numeric.to_numpy(dtype=np.float64, copy=False)
            finite = np.isfinite(arr)
            if day_split:
                finite &= np.abs(arr) <= np.finfo(np.float32).max
            bad_mask = ~finite.all(axis=1)
            bad_count = int(bad_mask.sum())
            file_stats["removed_nonfinite_or_nonnumeric"] += bad_count
            report["totals"]["removed_nonfinite_or_nonnumeric"] += bad_count
            if bad_count:
                per_col = (~finite).sum(axis=0)
                report["nonfinite_per_feature"].update(
                    {k: int(v) for k, v in zip(feature_cols, per_col) if v}
                )
            numeric = numeric.loc[~bad_mask].copy()
            chunk = chunk.loc[~bad_mask]
            targets = targets[~bad_mask]
            if chunk.empty:
                continue

            if overlap is not None:
                fresh = overlap.keep(DAY_SPLITS[day], chunk["Flow ID"], numeric)
                removed = int((~fresh).sum())
                file_stats["removed_cross_split_overlap"] += removed
                report["totals"]["removed_cross_split_overlap"] += removed
                numeric = numeric.iloc[fresh].copy()
                chunk = chunk.iloc[fresh]
                targets = targets[fresh]
                if numeric.empty:
                    continue

            numeric["target"] = targets
            if not args.keep_duplicates:
                # Для ускорения используем детерминированное 64-битное хеширование pandas.
                signatures = pd.util.hash_pandas_object(numeric, index=False).to_numpy(
                    dtype=np.uint64
                )
                fresh = np.fromiter(
                    (int(h) not in seen for h in signatures),
                    dtype=bool,
                    count=len(signatures),
                )
                # Удаляем также повторы внутри одной порции.
                seen_local = set()
                for i, h in enumerate(signatures):
                    v = int(h)
                    if fresh[i] and v not in seen_local:
                        seen_local.add(v)
                    else:
                        fresh[i] = False
                seen.update(seen_local)
                n_duplicates = int((~fresh).sum())
                file_stats["removed_exact_feature_target_duplicates"] += n_duplicates
                report["totals"][
                    "removed_exact_feature_target_duplicates"
                ] += n_duplicates
                numeric = numeric.iloc[fresh].copy()
                chunk = chunk.iloc[fresh]
            else:
                file_stats["removed_exact_feature_target_duplicates"] += 0
            if numeric.empty:
                continue

            # Отмечаем постоянные признаки для проверки.
            # Правило выбора столбцов обучают без доступа к тестовым данным.
            per_min = numeric[feature_cols].min(axis=0)
            per_max = numeric[feature_cols].max(axis=0)
            for col in feature_cols:
                observed_min[col] = min(observed_min[col], float(per_min[col]))
                observed_max[col] = max(observed_max[col], float(per_max[col]))

            if day_split:
                assign = np.full(len(chunk), DAY_SPLITS[day], dtype="<U5")
            else:
                assign = split_flow_ids(chunk["Flow ID"], args.train_share, args.valid_share, args.seed)
            for split in SPLIT_NAMES:
                mask = assign == split
                rows = int(mask.sum())
                if not rows:
                    continue
                subset = numeric.loc[mask, feature_cols + ["target"]]
                dest = args.output_dir / f"{split}.csv"
                subset.to_csv(
                    dest,
                    mode="a" if written[split] else "w",
                    index=False,
                    header=not written[split],
                    float_format="%.17g",
                )
                if day_split:
                    labels = original_labels.loc[subset.index]
                    labels_written[split].update(labels.tolist())
                    if split == "test":
                        offset = report["splits"][split]["rows"]
                        pd.DataFrame({"row_index": np.arange(offset, offset + rows),
                                      "label": labels.to_numpy(),
                                      "target": subset["target"].to_numpy()}).to_csv(
                            annotation_path, mode="a" if written[split] else "w",
                            index=False, header=not written[split])
                written[split] = True
                report["splits"][split]["rows"] += rows
                file_stats[f"{split}_rows"] += rows
                report["target_counts"][split].update(
                    as_jsonable_counter(subset["target"].value_counts().to_dict())
                )
        print(
            f'[OK] {path.name}: {file_stats["raw_rows"]:,} rows read, '
            f'{file_stats["removed_nonfinite_or_nonnumeric"]:,} non-finite, '
            f'{file_stats["removed_exact_feature_target_duplicates"]:,} exact duplicates, '
            f'{file_stats["removed_cross_split_overlap"]:,} earlier-split matches',
            flush=True,
        )

    # Записываем заголовки CSV даже для пустых выборок.
    for split in SPLIT_NAMES:
        if not written[split]:
            pd.DataFrame(columns=feature_cols + ["target"]).to_csv(
                args.output_dir / f"{split}.csv", index=False
            )

    report["globally_constant_columns_for_review_only"] = [
        c
        for c in feature_cols
        if observed_min[c] == observed_max[c] and math.isfinite(observed_min[c])
    ]
    if report["totals"]["raw_rows"] == 0:
        raise ValueError("Input CSVs contain no data rows.")
    rows_total = sum(report["splits"][name]["rows"] for name in SPLIT_NAMES)
    report["splits_actual_shares"] = {
        name: (int(report["splits"][name]["rows"]) / rows_total if rows_total else 0)
        for name in SPLIT_NAMES
    }
    for name in SPLIT_NAMES:
        if not report["splits"][name]["rows"]:
            report["notes"].append(
                f"WARNING: {name} is empty; increase processed rows or adjust seed/shares."
            )
        if not report["target_counts"][name].get("1", 0):
            report["notes"].append(
                f"WARNING: {name} contains no ATTACK rows; investigate split and sample size."
            )

    # Сериализуем счётчики с сохранением строковых меток и целых чисел.
    for key in (
        "totals",
        "label_counts_raw",
        "attempted_labels_raw",
        "nonfinite_per_feature",
    ):
        report[key] = as_jsonable_counter(report[key])
    report["files"] = {
        name: as_jsonable_counter(values) for name, values in report["files"].items()
    }
    report["splits"] = {
        name: as_jsonable_counter(values) for name, values in report["splits"].items()
    }
    report["target_counts"] = {
        name: as_jsonable_counter(values)
        for name, values in report["target_counts"].items()
    }
    if overlap is not None:
        if not written["test"]:
            pd.DataFrame(columns=["row_index", "label", "target"]).to_csv(annotation_path, index=False)
        report["retained_labels_by_split"] = {
            split: as_jsonable_counter(counts) for split, counts in labels_written.items()
        }
        report["cross_split_overlap"] = overlap.report()
        report["test_annotations"] = {
            "path": TEST_ANNOTATIONS, "sha256": sha256_file(annotation_path),
            "test_csv_sha256": sha256_file(args.output_dir / "test.csv"),
        }

    with (args.output_dir / "report.json").open("w", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    with (args.output_dir / "features.json").open("w", encoding="utf-8") as out:
        json.dump(
            {
                "features": feature_cols,
                "target": "target",
                "excluded": sorted(EXCLUDE_FROM_FEATURES),
            },
            out,
            ensure_ascii=False,
            indent=2,
        )
    (args.output_dir / "requirements.txt").write_text(
        "numpy>=1.24,<3\npandas>=2.0,<3\n", encoding="utf-8"
    )
    if not args.skip_input_hashes:
        file_hashes = {p.name: sha256_file(p) for p in paths}
        with (args.output_dir / "report.json").open(encoding="utf-8") as inp:
            full_report = json.load(inp)
        full_report["sha256_inputs"] = file_hashes
        with (args.output_dir / "report.json").open("w", encoding="utf-8") as out:
            json.dump(full_report, out, ensure_ascii=False, indent=2)

    print("\nDone. Saved: train.csv, valid.csv, test.csv, report.json, features.json")
    print("Total rows written:", f"{rows_total:,}")
    for split in SPLIT_NAMES:
        print(
            f'  {split:5s}: {report["splits"][split].get("rows", 0):,} '
            f'(BENIGN={report["target_counts"][split].get("0",0):,}, '
            f'ATTACK={report["target_counts"][split].get("1",0):,})'
        )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory with monday.csv ... friday.csv",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to write train/valid/test CSV and JSON reports",
    )
    parser.add_argument(
        "--attempted",
        choices=("exclude", "benign", "attack"),
        default="exclude",
        help="What to do with Attempted labels (default: exclude)",
    )
    parser.add_argument("--train-share", type=float, default=0.70)
    parser.add_argument("--valid-share", type=float, default=0.15)
    parser.add_argument("--split-by", choices=("flow-id", "day"), default="flow-id",
                        help="day holds out Thursday for validation and Friday for test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=25_000)
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional for a fast smoke test: read only first N rows of each file",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Retain identical feature+target rows; default removes them",
    )
    parser.add_argument(
        "--skip-input-hashes",
        action="store_true",
        help="Skip computing sha256 checksums for full source files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting previously generated files in output directory",
    )
    args = parser.parse_args(argv)
    if args.chunksize < 1 or (
        args.max_rows_per_file is not None and args.max_rows_per_file < 1
    ):
        parser.error("--chunksize and --max-rows-per-file must be positive integers")
    return args


if __name__ == "__main__":
    try:
        sys.exit(run(parse_args()))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        sys.exit(2)
