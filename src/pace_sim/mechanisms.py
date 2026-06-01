from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import hypot

import numpy as np

from pace_sim.config import SimulationConfig
from pace_sim.entities import Link, Service, User
from pace_sim.preference import (
    net_utility,
    privatize_reports,
    project_preferences,
    utility_matrix,
)


@dataclass
class AllocationResult:
    mechanism: str
    assignments: dict[int, int]
    payments: dict[int, float]
    externality_charges: dict[int, float]
    social_welfare: float
    net_welfare: float
    payoff_violation_ratio: float
    served_users: int
    active_services: int
    group_count: int
    outlier_count: int
    average_payment: float
    average_externality_charge: float
    metadata: dict[str, float] = field(default_factory=dict)


def pace_policy(
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
    rng: np.random.Generator,
    temperature: float | None = None,
    confidence_threshold: float | None = None,
    use_congestion: bool = True,
    mechanism_name: str = "PACE",
) -> AllocationResult:
    scores = utility_matrix(
        users, services, links, config, use_congestion=use_congestion
    )
    reported = privatize_reports(
        scores,
        epsilon=config.ldp_epsilon,
        sensitivity=config.ldp_sensitivity,
        rng=rng,
    )
    projection = project_preferences(
        reported,
        temperature=temperature or config.projection_temperature,
        confidence_threshold=(
            config.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        ),
        iterations=config.projection_iterations,
    )

    assignments: dict[int, int] = {}
    payments: dict[int, float] = {}
    externalities: dict[int, float] = {}

    for member_indices in projection.clusters.values():
        group = [users[index] for index in member_indices]
        selected, _ = select_service_for_group(
            group, services, links, config, use_congestion=use_congestion
        )
        if selected is None:
            continue
        group_payments, group_externalities = externality_charges(
            group, services, selected, links, config, use_congestion=use_congestion
        )
        for user in group:
            assignments[user.user_id] = selected.service_id
            payments[user.user_id] = group_payments[user.user_id]
            externalities[user.user_id] = group_externalities[user.user_id]

    result = finalize_result(
        mechanism=mechanism_name,
        users=users,
        services=services,
        links=links,
        config=config,
        assignments=assignments,
        payments=payments,
        externality_charges=externalities,
        group_count=len(projection.clusters),
        outlier_count=len(projection.outliers),
    )
    result.metadata.update(
        {
            "responsibility_entropy": projection.entropy,
            "mean_projection_confidence": float(projection.confidence.mean()),
            "temperature": float(temperature or config.projection_temperature),
            "confidence_threshold": float(
                config.confidence_threshold
                if confidence_threshold is None
                else confidence_threshold
            ),
        }
    )
    return result


def geo_policy(
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
    rng: np.random.Generator,
) -> AllocationResult:
    del rng
    clusters: dict[int, list[User]] = {}
    for user in users:
        nearest = min(
            services,
            key=lambda service: hypot(user.x - service.x, user.y - service.y),
        )
        clusters.setdefault(nearest.service_id, []).append(user)

    assignments: dict[int, int] = {}
    payments: dict[int, float] = {}
    externalities: dict[int, float] = {}
    service_by_id = {service.service_id: service for service in services}

    for service_id, group in clusters.items():
        service = service_by_id[service_id]
        welfare = sum(
            net_utility(user, service, links, config, use_congestion=True)
            for user in group
        )
        welfare -= service.setup_cost
        if welfare <= 0:
            continue
        shares = setup_shares(group, service)
        for user in group:
            assignments[user.user_id] = service.service_id
            payments[user.user_id] = shares[user.user_id]
            externalities[user.user_id] = 0.0

    return finalize_result(
        mechanism="Geo-Activation",
        users=users,
        services=services,
        links=links,
        config=config,
        assignments=assignments,
        payments=payments,
        externality_charges=externalities,
        group_count=len(clusters),
        outlier_count=0,
    )


def oracle_policy(
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
    rng: np.random.Generator,
) -> AllocationResult:
    del rng
    if len(services) > config.oracle_max_services:
        assignments = greedy_oracle_assignments(users, services, links, config)
    else:
        assignments = exact_oracle_assignments(users, services, links, config)

    return finalize_result(
        mechanism="Oracle",
        users=users,
        services=services,
        links=links,
        config=config,
        assignments=assignments,
        payments={user_id: 0.0 for user_id in assignments},
        externality_charges={user_id: 0.0 for user_id in assignments},
        group_count=len(set(assignments.values())),
        outlier_count=len(users) - len(assignments),
    )


def select_service_for_group(
    group: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
    use_congestion: bool,
) -> tuple[Service | None, float]:
    best_service: Service | None = None
    best_welfare = -float("inf")

    for service in services:
        welfare = sum(
            net_utility(user, service, links, config, use_congestion=use_congestion)
            for user in group
        )
        welfare -= service.setup_cost
        if welfare > best_welfare:
            best_service = service
            best_welfare = welfare

    if best_welfare <= 0:
        return None, best_welfare
    return best_service, best_welfare


def setup_shares(group: list[User], service: Service) -> dict[int, float]:
    total_demand = sum(user.demand for user in group)
    if total_demand <= 0:
        return {user.user_id: service.setup_cost / len(group) for user in group}
    return {
        user.user_id: service.setup_cost * user.demand / total_demand
        for user in group
    }


def externality_charges(
    group: list[User],
    services: list[Service],
    selected: Service,
    links: list[Link],
    config: SimulationConfig,
    use_congestion: bool,
) -> tuple[dict[int, float], dict[int, float]]:
    shares = setup_shares(group, selected)
    payments: dict[int, float] = {}
    externalities: dict[int, float] = {}

    for user in group:
        others = [other for other in group if other.user_id != user.user_id]
        if not others:
            externality = 0.0
        else:
            welfare_others_with_user = sum(
                net_utility(
                    other, selected, links, config, use_congestion=use_congestion
                )
                for other in others
            )
            welfare_others_with_user -= selected.setup_cost

            welfare_without_user = 0.0
            for service in services:
                candidate = sum(
                    net_utility(
                        other, service, links, config, use_congestion=use_congestion
                    )
                    for other in others
                )
                candidate -= service.setup_cost
                welfare_without_user = max(welfare_without_user, candidate)

            externality = max(0.0, welfare_without_user - welfare_others_with_user)

        externalities[user.user_id] = float(externality)
        payments[user.user_id] = float(shares[user.user_id] + externality)

    return payments, externalities


def exact_oracle_assignments(
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
) -> dict[int, int]:
    best_assignments: dict[int, int] = {}
    best_score = 0.0
    service_ids = [service.service_id for service in services]
    service_by_id = {service.service_id: service for service in services}

    for size in range(1, len(service_ids) + 1):
        for subset_ids in combinations(service_ids, size):
            subset = [service_by_id[service_id] for service_id in subset_ids]
            setup_cost = sum(service.setup_cost for service in subset)
            score = -setup_cost
            assignments: dict[int, int] = {}

            for user in users:
                service, value = best_user_service(user, subset, links, config)
                if service is not None and value > 0:
                    assignments[user.user_id] = service.service_id
                    score += value

            if score > best_score:
                best_score = score
                best_assignments = assignments

    return best_assignments


def greedy_oracle_assignments(
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
) -> dict[int, int]:
    active: list[Service] = []
    remaining = list(services)
    best_score = 0.0
    best_assignments: dict[int, int] = {}

    while remaining:
        candidate_best = None
        candidate_score = best_score
        candidate_assignments = best_assignments
        for service in remaining:
            assignments, score = score_active_set(
                users, [*active, service], links, config
            )
            if score > candidate_score:
                candidate_best = service
                candidate_score = score
                candidate_assignments = assignments
        if candidate_best is None:
            break
        active.append(candidate_best)
        remaining.remove(candidate_best)
        best_score = candidate_score
        best_assignments = candidate_assignments

    return best_assignments


def score_active_set(
    users: list[User],
    active_services: list[Service],
    links: list[Link],
    config: SimulationConfig,
) -> tuple[dict[int, int], float]:
    assignments: dict[int, int] = {}
    score = -sum(service.setup_cost for service in active_services)
    for user in users:
        service, value = best_user_service(user, active_services, links, config)
        if service is not None and value > 0:
            assignments[user.user_id] = service.service_id
            score += value
    return assignments, score


def best_user_service(
    user: User,
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
) -> tuple[Service | None, float]:
    best_service: Service | None = None
    best_value = -float("inf")
    for service in services:
        value = net_utility(user, service, links, config, use_congestion=True)
        if value > best_value:
            best_service = service
            best_value = value
    return best_service, best_value


def finalize_result(
    mechanism: str,
    users: list[User],
    services: list[Service],
    links: list[Link],
    config: SimulationConfig,
    assignments: dict[int, int],
    payments: dict[int, float],
    externality_charges: dict[int, float],
    group_count: int,
    outlier_count: int,
) -> AllocationResult:
    user_by_id = {user.user_id: user for user in users}
    service_by_id = {service.service_id: service for service in services}
    active_service_ids = set(assignments.values())
    setup_cost = sum(service_by_id[service_id].setup_cost for service_id in active_service_ids)

    value_sum = 0.0
    congestion_sum = 0.0
    violations = 0
    for user_id, service_id in assignments.items():
        user = user_by_id[user_id]
        service = service_by_id[service_id]
        value = user.valuation(service, links, config)
        congestion = user.demand * service.path_price(links, config.lyapunov_v)
        payment = payments.get(user_id, 0.0)
        value_sum += value
        congestion_sum += congestion
        if value - congestion - payment < -1e-9:
            violations += 1

    served_users = len(assignments)
    denominator = max(len(users), 1)
    payment_values = list(payments.values())
    externality_values = list(externality_charges.values())

    return AllocationResult(
        mechanism=mechanism,
        assignments=assignments,
        payments=payments,
        externality_charges=externality_charges,
        social_welfare=float(value_sum - setup_cost),
        net_welfare=float(value_sum - congestion_sum - setup_cost),
        payoff_violation_ratio=float(violations / denominator),
        served_users=served_users,
        active_services=len(active_service_ids),
        group_count=group_count,
        outlier_count=outlier_count,
        average_payment=float(np.mean(payment_values)) if payment_values else 0.0,
        average_externality_charge=(
            float(np.mean(externality_values)) if externality_values else 0.0
        ),
    )


def apply_loads(
    result: AllocationResult,
    users: list[User],
    services: list[Service],
    links: list[Link],
) -> None:
    user_by_id = {user.user_id: user for user in users}
    service_by_id = {service.service_id: service for service in services}
    for user_id, service_id in result.assignments.items():
        user = user_by_id[user_id]
        service = service_by_id[service_id]
        for link_id in service.path:
            links[link_id].load += user.demand
