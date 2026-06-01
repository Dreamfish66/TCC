from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pace_sim.config import SimulationConfig
from pace_sim.entities import Link, Service, User


@dataclass
class SimulationState:
    links: list[Link]
    services: list[Service]
    users: list[User]


def create_state(config: SimulationConfig, rng: np.random.Generator) -> SimulationState:
    links = [
        Link(
            link_id=i,
            capacity=float(
                max(
                    1.0,
                    rng.normal(config.link_capacity_mean, config.link_capacity_std),
                )
            ),
            delay_ms=float(max(1.0, rng.normal(config.link_delay_ms, 1.2))),
        )
        for i in range(config.links)
    ]

    services: list[Service] = []
    max_hops = min(config.path_max_hops, config.links)
    min_hops = min(config.path_min_hops, max_hops)
    for service_id in range(config.services):
        hops = int(rng.integers(min_hops, max_hops + 1))
        path = tuple(int(x) for x in rng.choice(config.links, size=hops, replace=False))
        services.append(
            Service(
                service_id=service_id,
                path=path,
                setup_cost=config.setup_cost_base + config.setup_cost_per_hop * hops,
                x=float(rng.random()),
                y=float(rng.random()),
            )
        )

    users: list[User] = []
    for user_id in range(config.users):
        jitter = config.user_weight_jitter
        users.append(
            User(
                user_id=user_id,
                x=float(rng.random()),
                y=float(rng.random()),
                demand=float(rng.uniform(config.demand_min, config.demand_max)),
                weight_rate=float(config.weight_rate * rng.uniform(1 - jitter, 1 + jitter)),
                weight_delay=float(config.weight_delay * rng.uniform(1 - jitter, 1 + jitter)),
                weight_continuity=float(
                    config.weight_continuity * rng.uniform(1 - jitter, 1 + jitter)
                ),
            )
        )

    return SimulationState(links=links, services=services, users=users)


def advance_environment(
    state: SimulationState,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> None:
    for link in state.links:
        target = rng.normal(config.link_capacity_mean, config.link_capacity_std)
        link.capacity = float(max(1.0, 0.85 * link.capacity + 0.15 * target))

    for user in state.users:
        user.handover = bool(rng.random() < config.handover_probability)
        user.x = float(np.clip(user.x + rng.normal(0.0, config.mobility_step), 0.0, 1.0))
        user.y = float(np.clip(user.y + rng.normal(0.0, config.mobility_step), 0.0, 1.0))


def update_queues(links: list[Link]) -> float:
    for link in links:
        link.update_queue()
    return float(sum(link.queue for link in links))
