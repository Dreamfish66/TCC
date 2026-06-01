from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pace_sim.config import SimulationConfig
from pace_sim.entities import Link, Service, User


@dataclass
class ProjectionResult:
    responsibilities: np.ndarray
    assignments: np.ndarray
    confidence: np.ndarray
    clusters: dict[int, list[int]]
    outliers: list[int]
    entropy: float


def net_utility(
    user: User,
    service: Service,
    links: list[Link],
    config: SimulationConfig,
    use_congestion: bool = True,
) -> float:
    value = user.valuation(service, links, config)
    if not use_congestion:
        return value
    path_price = service.path_price(links, config.lyapunov_v)
    return value - user.demand * path_price


def utility_matrix(
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
    use_congestion: bool = True,
) -> np.ndarray:
    matrix = np.zeros((len(users), len(services)), dtype=float)
    for user_index, user in enumerate(users):
        for service_index, service in enumerate(services):
            matrix[user_index, service_index] = net_utility(
                user, service, links, config, use_congestion=use_congestion
            )
    return matrix


def privatize_reports(
    matrix: np.ndarray,
    epsilon: float,
    sensitivity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if epsilon <= 0:
        return rng.permutation(matrix, axis=1)
    scale = sensitivity / max(epsilon, 1e-9)
    return matrix + rng.laplace(0.0, scale, size=matrix.shape)


def project_preferences(
    scores: np.ndarray,
    temperature: float,
    confidence_threshold: float,
    iterations: int,
) -> ProjectionResult:
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D user-service matrix")
    if scores.shape[1] == 0:
        raise ValueError("at least one service is required")

    tau = max(float(temperature), 1e-6)
    weights = np.full(scores.shape[1], 1.0 / scores.shape[1])
    responsibilities = np.zeros_like(scores, dtype=float)

    for _ in range(max(1, iterations)):
        logits = scores / tau + np.log(weights + 1e-12)
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        responsibilities = exp_logits / np.maximum(
            exp_logits.sum(axis=1, keepdims=True), 1e-12
        )
        weights = responsibilities.mean(axis=0)

    assignments = responsibilities.argmax(axis=1)
    confidence = responsibilities.max(axis=1)

    clusters: dict[int, list[int]] = {}
    outliers: list[int] = []
    best_scores = scores.max(axis=1)
    for user_index, service_index in enumerate(assignments):
        if confidence[user_index] < confidence_threshold or best_scores[user_index] <= 0:
            outliers.append(user_index)
        else:
            clusters.setdefault(int(service_index), []).append(user_index)

    row_entropy = -np.sum(
        responsibilities * np.log(np.maximum(responsibilities, 1e-12)),
        axis=1,
    )
    entropy = float(row_entropy.mean())
    return ProjectionResult(
        responsibilities=responsibilities,
        assignments=assignments,
        confidence=confidence,
        clusters=clusters,
        outliers=outliers,
        entropy=entropy,
    )
