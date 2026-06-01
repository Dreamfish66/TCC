from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """Configuration for a complete simulation run."""

    slots: int = 80
    users: int = 120
    services: int = 10
    links: int = 24
    seed: int = 7

    link_capacity_mean: float = 48.0
    link_capacity_std: float = 6.0
    link_delay_ms: float = 8.0
    path_min_hops: int = 2
    path_max_hops: int = 5

    demand_min: float = 1.0
    demand_max: float = 5.0
    setup_cost_base: float = 35.0
    setup_cost_per_hop: float = 4.0

    weight_rate: float = 14.0
    weight_delay: float = 0.45
    weight_continuity: float = 18.0
    user_weight_jitter: float = 0.12

    handover_probability: float = 0.18
    handover_rate_loss: float = 0.12
    handover_delay_ms: float = 5.0
    handover_failure_probability: float = 0.05

    mobility_step: float = 0.035
    lyapunov_v: float = 100.0

    projection_temperature: float = 10.0
    confidence_threshold: float = 0.20
    projection_iterations: int = 3
    ldp_epsilon: float = 3.0
    ldp_sensitivity: float = 3.0

    adaptation_threshold: float = 0.10
    tau_shrink: float = 0.92
    tau_grow: float = 1.04
    confidence_step_up: float = 0.03
    confidence_step_down: float = 0.015

    oracle_max_services: int = 14
