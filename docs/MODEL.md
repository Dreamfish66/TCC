# Simulation Model

This note summarizes the abstractions implemented in `pace_sim`.

## Network

The network is a set of directed logical links. Each link has a time-varying
capacity, propagation delay, current load, and virtual queue backlog. After
each slot, the backlog is updated as:

```text
Q_e(t + 1) = max(Q_e(t) + L_e(t) - C_e(t), 0)
```

The queue price used by congestion-aware mechanisms is:

```text
rho_e(t) = Q_e(t) / V
```

where `V` is the Lyapunov control parameter.

## Users And Services

Users have traffic demand, location, handover state, and heterogeneous
preference weights for rate, delay, and service continuity. Candidate service
instances are mapped to multi-hop network paths and have a path-bound setup
cost.

The simulator uses a compact valuation model:

```text
value = w_rate * log(1 + effective_rate)
        - w_delay * path_delay
        - w_continuity * continuity_loss
```

Congestion-aware selection uses `value - demand * path_price`.

## PACE Policy

The `pace` policy has three reusable steps:

1. Preference projection: reported user-service scores are projected into
   soft responsibilities using a temperature-controlled softmax.
2. Localized activation selection: each projected group selects the service
   that maximizes congestion-adjusted group welfare.
3. Externality-aware charges: each served user pays a demand-proportional
   setup share plus an approximate leave-one-out externality charge.

The simulator reports transfers for payoff diagnostics, but social welfare
metrics treat payments as internal transfers.

## Baselines

The package includes three compact baselines:

- `oracle`: exact subset activation for small service sets;
- `geo`: location-based grouping followed by localized activation;
- `no_congestion`: PACE ablation with queue prices disabled during selection.
