# Zero-Day Expert-Constrained DRL Plan

This document captures the implementation plan for adapting the current `server/server_` hybrid IDS into a zero-day defense workflow where GraphRAG + LLM guidance reduces DRL exploration cost and improves fast containment decisions in fog-enabled IoT networks.

## Goal

Build a zero-day decision loop where:

1. A suspected zero-day event arrives at the fog layer.
2. GraphRAG retrieves the most relevant infrastructure and incident context.
3. An LLM-derived expert policy produces semantic guidance and safe action priors.
4. A DRL policy makes a fast containment decision.
5. A policy-constraint or arbitration layer keeps the DRL policy close to the expert policy in uncertain regions.
6. Outcomes are stored in memory and replay buffers for offline improvement.

## Problem Framing

### State `s_t`

The zero-day decision state should include:

- Packet and flow telemetry
- Mobility and handover context
- Local topology context: base station, edge server, fog node
- System load and queue pressure
- Novelty and uncertainty signals
- Retrieved GraphRAG incident context
- LLM semantic features and expert action priors

### Action `a_t`

Keep the action space small and operationally safe:

- `allow_and_monitor`
- `rate_limit`
- `mirror_to_deep_inspection`
- `quarantine_device`
- `block_flow`
- `handover_to_cloud_analysis`
- `broadcast_local_alert`
- `push_temporary_policy_rule`

### Reward

The reward should optimize for:

- High zero-day recall
- Low false positives
- Fast containment
- Low service disruption
- Low cloud escalation cost
- Low unsafe exploration cost

## Workflow Mapping

Map the target workflow onto this repository as follows:

- `LLM Driving Expert` -> `Zero-Day Semantic Expert`
- `Prompt Generator` -> event-to-prompt compiler using telemetry + GraphRAG context
- `Action Extractor` -> structured expert-policy parser
- `Environment` -> fog and edge defense environment
- `LLM-Intervened Interaction Mechanism` -> action arbitrator
- `Policy Constraint` -> divergence penalty or expert-constrained arbitration
- `Memory-Guided Meta-Controller` -> incident replay and retrieval controller

## Phased Build Plan

### Phase 1: Advisory Expert

Deliverables:

- GraphRAG view over city-scale infrastructure
- Prompt builder for attack event + local graph neighborhood + prior incidents
- Structured expert-policy output:
  - attack family hypothesis
  - confidence
  - action ranking
  - forbidden actions
  - semantic risk vector

Success criteria:

- Machine-readable expert guidance
- Stable schema
- Fast enough for cloud advisory mode

### Phase 2: Offline DRL Warm Start

Deliverables:

- Replay or simulator environment for zero-day containment
- Offline RL or imitation warm start from logs, analyst feedback, and expert priors
- DRL state using telemetry + graph embedding + semantic features

Success criteria:

- Better time-to-containment than rules
- Fewer unsafe exploratory actions than unconstrained DRL

### Phase 3: Expert-Constrained DRL

Deliverables:

- Constraint function `c(pi, pi^e)` using JS or KL divergence
- Lagrangian update for adaptive constraint strength
- Uncertainty-aware enforcement:
  - stronger near unseen states
  - weaker where replay support is strong

Success criteria:

- Reduced exploration cost
- Improved zero-day recall
- Bounded operational disruption

### Phase 4: Shadow Then Controlled Online Learning

Deliverables:

- Shadow deployment with parallel logging of:
  - expert recommendation
  - DRL recommendation
  - applied action
  - reward and analyst outcome
- Limited autonomy with safety whitelist
- Periodic batch retraining from replay and confirmed incidents

Success criteria:

- Safe online rollout
- Measurable improvement over time

## Memory-Guided Meta-Controller

Persist:

- attack record
- translated flow
- GraphRAG context
- prompt payload
- expert prior
- DRL proposal
- applied action
- reward
- analyst feedback

Use memory to:

- retrieve similar incidents
- adapt expert constraint strength
- tune exploration rate
- trigger retraining when new clusters appear

## Evaluation Metrics

Primary metrics:

- zero-day recall
- false positive rate
- mean time to detect
- mean time to contain
- cloud escalation rate
- end-to-end fog latency
- policy divergence from expert prior
- unsafe action rate
- GraphRAG retrieval latency

Ablations:

- DRL only
- LLM/RAG only
- DRL + semantic features
- DRL + action masking
- DRL + divergence constraint
- full system with memory controller

## First Implementation Slice In This Repo

The first slice should not attempt full constrained RL immediately. Instead:

1. Add a shared zero-day schema and action space.
2. Build an expert-guidance module that converts a suspected attack into:
   - semantic state
   - GraphRAG context view
   - expert action prior
   - forbidden actions
3. Add a fog-side arbitration module that blends:
   - DRL proposal
   - expert policy
   - safety fallback logic
4. Persist the expert guidance and applied action in logs and replay buffers.

This establishes the interfaces needed for later constrained DRL work while producing immediate, visible behavior in the current fog/cloud stack.
