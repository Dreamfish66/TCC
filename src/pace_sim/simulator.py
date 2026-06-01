from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from pace_sim.config import SimulationConfig
from pace_sim.mechanisms import (
    apply_loads,
    geo_policy,
    oracle_policy,
    pace_policy,
)
from pace_sim.metrics import row_from_result
from pace_sim.topology import advance_environment, create_state, update_queues


class Simulator:
    """Run comparable simulations for all configured mechanisms."""

    def __init__(self, config: SimulationConfig):
        self.config = config

    def run(self, mechanisms: Iterable[str] | None = None) -> pd.DataFrame:
        mechanism_names = list(mechanisms or ["pace", "oracle", "geo", "no_congestion"])
        rows: list[dict[str, float | int | str]] = []

        for index, name in enumerate(mechanism_names):
            normalized = name.lower().replace("-", "_")
            state_rng = np.random.default_rng(self.config.seed)
            env_rng = np.random.default_rng(self.config.seed + 10_000)
            policy_rng = np.random.default_rng(self.config.seed + 20_000 + index)
            state = create_state(self.config, state_rng)

            temperature = self.config.projection_temperature
            confidence = self.config.confidence_threshold

            for slot in range(self.config.slots):
                advance_environment(state, self.config, env_rng)

                if normalized == "pace":
                    result = pace_policy(
                        state.users,
                        state.services,
                        state.links,
                        self.config,
                        policy_rng,
                        temperature=temperature,
                        confidence_threshold=confidence,
                        use_congestion=True,
                        mechanism_name="PACE",
                    )
                elif normalized in {"no_congestion", "pace_no_congestion"}:
                    result = pace_policy(
                        state.users,
                        state.services,
                        state.links,
                        self.config,
                        policy_rng,
                        temperature=temperature,
                        confidence_threshold=confidence,
                        use_congestion=False,
                        mechanism_name="PACE (No-Congestion)",
                    )
                elif normalized in {"oracle", "dpp_oracle"}:
                    result = oracle_policy(
                        state.users,
                        state.services,
                        state.links,
                        self.config,
                        policy_rng,
                    )
                elif normalized in {"geo", "geo_activation"}:
                    result = geo_policy(
                        state.users,
                        state.services,
                        state.links,
                        self.config,
                        policy_rng,
                    )
                else:
                    raise ValueError(f"unknown mechanism: {name}")

                apply_loads(result, state.users, state.services, state.links)
                queue_backlog = update_queues(state.links)
                rows.append(
                    row_from_result(
                        slot=slot,
                        result=result,
                        queue_backlog=queue_backlog,
                        total_users=self.config.users,
                    )
                )

                if normalized in {"pace", "no_congestion", "pace_no_congestion"}:
                    if result.payoff_violation_ratio > self.config.adaptation_threshold:
                        temperature *= self.config.tau_shrink
                        confidence = min(
                            1.0, confidence + self.config.confidence_step_up
                        )
                    else:
                        temperature *= self.config.tau_grow
                        confidence = max(
                            0.0, confidence - self.config.confidence_step_down
                        )

        return pd.DataFrame(rows)
