from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_KEYS = [
    "train_no",
    "run_date",
    "seq_k",
]

REQUIRED_COLUMNS = [
    *GROUP_KEYS,
    "seq_j",
    "prediction_time",
    "target_scheduled_arrival",
    "pred_p50",
    "pred_p90",
    "eta_p50",
    "eta_p90",
]


def apply_eta_consistency(
    forecasts: pd.DataFrame,
) -> pd.DataFrame:

    result = forecasts.copy(deep=True)

    if result.empty:
        return result

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Missing forecast columns: {missing}"
        )

    if result.duplicated(
        [*GROUP_KEYS, "seq_j"]
    ).any():
        raise ValueError(
            "Duplicate forecast targets"
        )

    result = result.sort_values(
        [*GROUP_KEYS, "seq_j"]
    ).reset_index(drop=True)

    datetime_columns = [
        "prediction_time",
        "target_scheduled_arrival",
        "eta_p50",
        "eta_p90",
    ]

    for column in datetime_columns:

        result[column] = pd.to_datetime(
            result[column],
            errors="raise",
        )

        if result[column].isna().any():
            raise ValueError(
                f"Missing timestamp: {column}"
            )

    if result[[*GROUP_KEYS, "seq_j"]].isna().any().any():
        raise ValueError(
            "Missing forecast identifiers"
        )

    if not np.isfinite(
        result[["pred_p50", "pred_p90"]]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite delay predictions"
        )

    if (
        result["seq_j"] <= result["seq_k"]
    ).any():
        raise ValueError(
            "Target must be downstream"
        )

    observation_counts = (
        result.groupby(GROUP_KEYS)
        ["prediction_time"].nunique()
    )

    if observation_counts.gt(1).any():
        raise ValueError(
            "Conflicting observation timestamps"
        )

    # Preserve the original inputs and recompute from them on repeated calls.
    raw_columns = [
        "raw_pred_p50", "raw_pred_p90", "raw_eta_p50", "raw_eta_p90",
    ]
    present = [column for column in raw_columns if column in result.columns]
    if present and len(present) != len(raw_columns):
        raise ValueError("Incomplete raw forecast metadata")

    for quantile in ["p50", "p90"]:
        if not present:
            result[f"raw_pred_{quantile}"] = result[f"pred_{quantile}"]
            result[f"raw_eta_{quantile}"] = result[f"eta_{quantile}"]
        else:
            raw_eta = pd.to_datetime(result[f"raw_eta_{quantile}"], errors="raise")
            raw_pred = result[f"raw_pred_{quantile}"].to_numpy(dtype=float)
            if raw_eta.isna().any() or not np.isfinite(raw_pred).all():
                raise ValueError("Invalid raw forecast metadata")
            result[f"eta_{quantile}"] = raw_eta
            result[f"pred_{quantile}"] = result[f"raw_pred_{quantile}"]

    # Constraint 1:
    # No arrival before observed departure.

    result["eta_p50"] = result[
        ["eta_p50", "prediction_time"]
    ].max(axis=1)

    result["eta_p90"] = result[
        ["eta_p90", "prediction_time"]
    ].max(axis=1)

    # Constraint 2:
    # P50 ETAs must be nondecreasing.

    result["eta_p50"] = (
        result.groupby(GROUP_KEYS)["eta_p50"]
        .cummax()
    )

    # Constraint 3:
    # P90 must not be earlier than P50.

    result["eta_p90"] = result[
        ["eta_p90", "eta_p50"]
    ].max(axis=1)

    # P90 ETAs must also be nondecreasing.

    result["eta_p90"] = (
        result.groupby(GROUP_KEYS)["eta_p90"]
        .cummax()
    )

    # Record how much each ETA was adjusted.

    for quantile in ["p50", "p90"]:

        result[f"{quantile}_adjustment_minutes"] = (
            result[f"eta_{quantile}"]
            - result[f"raw_eta_{quantile}"]
        ).dt.total_seconds() / 60

        # Keep unmodified delay predictions exact.

        adjusted_delay = (
            result[f"eta_{quantile}"]
            - result["target_scheduled_arrival"]
        ).dt.total_seconds() / 60

        result[f"pred_{quantile}"] = np.where(
            result[f"{quantile}_adjustment_minutes"] > 0,
            adjusted_delay,
            result[f"raw_pred_{quantile}"],
        )

    result["eta_adjusted"] = (
        result["p50_adjustment_minutes"].gt(0)
        | result["p90_adjustment_minutes"].gt(0)
    )

    result["eta_consistency_policy"] = (
        "forward_cumulative_max_v1"
    )

    return result


def audit_eta_consistency(
    forecasts: pd.DataFrame,
) -> dict:

    if forecasts.empty:

        return {
            "rows": 0,
            "p50_before_observation": 0,
            "p90_before_observation": 0,
            "p50_non_monotonic": 0,
            "p90_non_monotonic": 0,
            "quantile_order_violation": 0,
            "affected_rows": 0,
            "passed": True,
        }

    frame = forecasts.sort_values(
        [*GROUP_KEYS, "seq_j"]
    ).copy()

    flags = pd.DataFrame(
        index=frame.index
    )

    flags["p50_before_observation"] = (
        frame["eta_p50"]
        < frame["prediction_time"]
    )

    flags["p90_before_observation"] = (
        frame["eta_p90"]
        < frame["prediction_time"]
    )

    flags["p50_non_monotonic"] = (
        frame.groupby(GROUP_KEYS)["eta_p50"]
        .diff()
        .dt.total_seconds()
        .lt(0)
    )

    flags["p90_non_monotonic"] = (
        frame.groupby(GROUP_KEYS)["eta_p90"]
        .diff()
        .dt.total_seconds()
        .lt(0)
    )

    flags["quantile_order_violation"] = (
        (frame["eta_p90"] < frame["eta_p50"])
        | (
            frame["pred_p90"]
            < frame["pred_p50"] - 1e-9
        )
    )

    affected = int(
        flags.any(axis=1).sum()
    )

    return {
        "rows": len(frame),
        **{
            column: int(flags[column].sum())
            for column in flags.columns
        },
        "affected_rows": affected,
        "passed": affected == 0,
    }
