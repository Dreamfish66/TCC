from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pace_sim.config import SimulationConfig


@dataclass
class Link:
    link_id: int
    capacity: float
    delay_ms: float
    queue: float = 0.0
    load: float = 0.0

    def price(self, control_v: float) -> float:
        return self.queue / max(control_v, 1e-9)

    def update_queue(self) -> None:
        self.queue = max(self.queue + self.load - self.capacity, 0.0)
        self.load = 0.0


@dataclass(frozen=True)
class Service:
    service_id: int
    path: tuple[int, ...]
    setup_cost: float
    x: float
    y: float

    def path_price(self, links: list[Link], control_v: float) -> float:
        return sum(links[link_id].price(control_v) for link_id in self.path)

    def bottleneck_capacity(self, links: list[Link]) -> float:
        return min(links[link_id].capacity for link_id in self.path)

    def delay_ms(self, links: list[Link]) -> float:
        return sum(links[link_id].delay_ms for link_id in self.path)


@dataclass
class User:
    user_id: int
    x: float
    y: float
    demand: float
    weight_rate: float
    weight_delay: float
    weight_continuity: float
    handover: bool = False

    def valuation(
        self,
        service: Service,
        links: list[Link],
        config: SimulationConfig,
    ) -> float:
        rate = service.bottleneck_capacity(links)
        if self.handover:
            rate *= 1.0 - config.handover_rate_loss

        delay = service.delay_ms(links)
        if self.handover:
            delay += config.handover_delay_ms

        continuity_loss = 0.0
        if self.handover:
            continuity_loss = config.handover_failure_probability

        raw = (
            self.weight_rate * np.log1p(rate)
            - self.weight_delay * delay
            - self.weight_continuity * continuity_loss
        )
        return max(float(raw), 0.0)
