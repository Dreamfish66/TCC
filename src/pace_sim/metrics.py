from __future__ import annotations

import pandas as pd

from pace_sim.mechanisms import AllocationResult


def row_from_result(
    slot: int,
    result: AllocationResult,
    queue_backlog: float,
    total_users: int,
) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {
        "slot": slot,
        "mechanism": result.mechanism,
        "social_welfare": result.social_welfare,
        "net_welfare": result.net_welfare,
        "queue_backlog": queue_backlog,
        "payoff_violation_ratio": result.payoff_violation_ratio,
        "served_users": result.served_users,
        "served_user_ratio": result.served_users / max(total_users, 1),
        "active_services": result.active_services,
        "group_count": result.group_count,
        "outlier_count": result.outlier_count,
        "average_payment": result.average_payment,
        "average_externality_charge": result.average_externality_charge,
    }
    row.update(result.metadata)
    return row


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "social_welfare",
        "net_welfare",
        "queue_backlog",
        "payoff_violation_ratio",
        "served_user_ratio",
        "active_services",
        "average_payment",
        "average_externality_charge",
    ]
    existing = [column for column in columns if column in df.columns]
    return (
        df.groupby("mechanism", sort=False)[existing]
        .agg(["mean", "std", "min", "max"])
        .round(4)
    )
