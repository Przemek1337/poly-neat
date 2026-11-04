"""Reducing stored run records to per-cell aggregates and a Friedman matrix."""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

METRIC_NAMES: tuple[str, ...] = (
    "test_macro_f1",
    "test_accuracy",
    "train_macro_f1",
    "train_accuracy",
    "runtime_seconds",
    "generations_completed",
    "plateau_generation",
)
"""Per-run scalars that get a mean/spread summary in the aggregates."""

SUMMARY_SUFFIXES: tuple[str, ...] = (
    "mean",
    "standard_deviation",
    "median",
    "minimum",
    "maximum",
    "count",
)
"""``count`` is included on purpose: it is the denominator of ``mean``, and a
mean whose denominator is not written down cannot be checked by hand. It can
differ from ``successful_runs`` when a metric is missing on an otherwise
successful run - ``plateau_generation`` is ``None`` for a run with no
generations."""

STANDARD_DEVIATION_IS_SAMPLE = True
"""The reported spread is the sample standard deviation, divisor ``n - 1``.

The runs of a cell are a sample from the algorithm's run-to-run distribution,
so Bessel's correction applies. This matches ``statistics.stdev``, numpy's
``std(ddof=1)``, R's ``sd()`` and Excel's ``STDEV()`` - but not numpy's default
``std()``, which divides by ``n`` and comes out about 3.4 percent smaller at
``n = 15`` (so the ``n - 1`` value is about 3.5 percent larger). It
deliberately differs from ``benchmarks/run_benchmark.py``, which reports the
population value."""

AGGREGATE_FIELD_NAMES: tuple[str, ...] = (
    "dataset",
    "algorithm",
    "successful_runs",
    "failed_runs",
    "number_of_samples",
    "number_of_features",
    "number_of_classes",
    *[
        f"{metric_name}_{suffix}"
        for metric_name in METRIC_NAMES
        for suffix in SUMMARY_SUFFIXES
    ],
)


def write_json_atomically(payload: dict[str, object], json_path: Path) -> None:
    """Write ``payload`` to ``json_path`` via a temporary file and one rename."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = json_path.with_suffix(json_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary_path, json_path)


def load_run_records(runs_directory: Path) -> list[dict[str, object]]:
    """Read every ``*.json`` run record in ``runs_directory``.

    Args:
        runs_directory: Directory the sweep wrote its per-run files into.

    Returns:
        The records, sorted by dataset, algorithm and run index so that
        aggregation and CSV output are deterministic.
    """
    records: list[dict[str, object]] = []
    for json_path in sorted(runs_directory.glob("*.json")):
        try:
            records.append(json.loads(json_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError) as read_error:
            print(f"skipping unreadable run record {json_path.name}: {read_error}")
    records.sort(
        key=lambda record: (
            str(record.get("dataset")),
            str(record.get("algorithm")),
            int(record.get("run_index") or 0),
        )
    )
    return records


def summarize_values(values: list[float]) -> dict[str, float | None]:
    """Mean, sample standard deviation, median, min, max and count.

    Args:
        values: Observations to summarise; may be empty.

    Returns:
        A dict whose statistics are ``None`` when there is nothing to summarise.
        ``standard_deviation`` is the sample standard deviation (divisor
        ``n - 1``), and ``None`` for a single observation, where it is
        undefined; see :data:`STANDARD_DEVIATION_IS_SAMPLE`.
    """
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return {
            "mean": None,
            "standard_deviation": None,
            "median": None,
            "minimum": None,
            "maximum": None,
            "count": 0,
        }
    values = finite_values
    return {
        "mean": statistics.fmean(values),
        "standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "count": len(values),
    }


def aggregate_run_records(run_records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Group runs by ``(dataset, algorithm)`` and summarise each group.

    Args:
        run_records: Records as stored by the sweep.

    Returns:
        One aggregate record per cell, sorted by dataset then algorithm.
    """
    records_by_cell: dict[tuple[str, str], list[dict[str, object]]] = {}
    for record in run_records:
        key = (str(record.get("dataset")), str(record.get("algorithm")))
        records_by_cell.setdefault(key, []).append(record)

    aggregates: list[dict[str, object]] = []
    for (dataset_key, algorithm_name), cell_records in sorted(records_by_cell.items()):
        successful = [record for record in cell_records if record.get("status") == "ok"]
        aggregate: dict[str, object] = {
            "dataset": dataset_key,
            "algorithm": algorithm_name,
            "successful_runs": len(successful),
            "failed_runs": len(cell_records) - len(successful),
        }
        for shape_field in ("number_of_samples", "number_of_features", "number_of_classes"):
            observed_shapes = [
                record[shape_field]
                for record in cell_records
                if record.get(shape_field) is not None
            ]
            aggregate[shape_field] = observed_shapes[0] if observed_shapes else None

        for metric_name in METRIC_NAMES:
            observed = [
                float(record[metric_name])
                for record in successful
                if record.get(metric_name) is not None
            ]
            summary = summarize_values(observed)
            for suffix in SUMMARY_SUFFIXES:
                aggregate[f"{metric_name}_{suffix}"] = summary[suffix]
        aggregates.append(aggregate)
    return aggregates


def write_aggregates_csv(aggregate_records: list[dict[str, object]], csv_path: Path) -> None:
    """Write per-cell aggregates in :data:`AGGREGATE_FIELD_NAMES` order."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=list(AGGREGATE_FIELD_NAMES), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(aggregate_records)


@dataclass(frozen=True)
class MetricMatrix:
    """A complete algorithm-by-problem matrix, ready for the Friedman test.

    Attributes:
        dataset_keys: Row labels, in order.
        algorithm_names: Column labels, in order.
        values: ``values[row][column]`` is that cell's mean metric.
        excluded_dataset_keys: Datasets dropped because some algorithm has no
            successful run there. Friedman needs a complete matrix, and
            inventing a value for a run that never finished would be worse than
            saying which datasets could not take part.
    """

    dataset_keys: list[str]
    algorithm_names: list[str]
    values: list[list[float]]
    excluded_dataset_keys: list[str]


def build_metric_matrix(
    aggregate_records: list[dict[str, object]], metric_name: str
) -> MetricMatrix:
    """Lay the per-cell means out as a dataset-by-algorithm matrix.

    Args:
        aggregate_records: Output of :func:`aggregate_run_records`.
        metric_name: Base metric name, e.g. ``"test_macro_f1"``; that metric's
            ``_mean`` column is what lands in the matrix.

    Returns:
        The assembled :class:`MetricMatrix`.
    """
    mean_field = f"{metric_name}_mean"
    algorithm_names = sorted({str(record["algorithm"]) for record in aggregate_records})
    mean_by_cell = {
        (str(record["dataset"]), str(record["algorithm"])): record.get(mean_field)
        for record in aggregate_records
    }

    included_dataset_keys: list[str] = []
    excluded_dataset_keys: list[str] = []
    for dataset_key in sorted({str(record["dataset"]) for record in aggregate_records}):
        cell_values = [
            mean_by_cell.get((dataset_key, algorithm_name))
            for algorithm_name in algorithm_names
        ]
        if any(
            value is None or not math.isfinite(float(value)) for value in cell_values
        ):
            excluded_dataset_keys.append(dataset_key)
        else:
            included_dataset_keys.append(dataset_key)

    values = [
        [
            float(mean_by_cell[(dataset_key, algorithm_name)])  # type: ignore[arg-type]
            for algorithm_name in algorithm_names
        ]
        for dataset_key in included_dataset_keys
    ]
    return MetricMatrix(
        dataset_keys=included_dataset_keys,
        algorithm_names=algorithm_names,
        values=values,
        excluded_dataset_keys=excluded_dataset_keys,
    )
