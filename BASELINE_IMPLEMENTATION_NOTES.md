# Baseline implementation notes

This file records what is implemented so the experiment is auditable.

## MeritFed
Source concept: *Selective Collaboration for Robust Federated Learning* (Tupitsa et al., CPAL/PMLR 2026).

Published principle: choose non-negative aggregation weights on the simplex by approximately minimizing a target validation loss after the aggregated stochastic/pseudo-gradient step.

Implementation here: zero-order symmetric finite-difference optimization in aggregation-logit space, followed by softmax/simplex normalization. Defaults: 5 auxiliary iterations, learning rate 0.1, perturbation radius 0.05.

## FLAURA
Source: *Adaptive trust evaluation and representation-based robust aggregation against poisoning attacks in federated learning* (Scientific Reports, 2026).

Published principle: penultimate-layer representation (PLR), robust geometric-median global center, MMD-based local consistency with adaptive knee detection, then hard filtering plus trust-weighted soft aggregation.

Implementation here: penultimate features are captured from the final linear layer input on the common server auxiliary set. RBF-MMD is approximated with random Fourier features for scalability. A geometric median produces global centrality; an adaptive elbow/neighborhood rule produces local consistency; low composite-trust clients are filtered and retained clients are trust weighted.

This is an independent paper-aligned implementation, not author code.

## FedVSA
Source: *Towards value-sensitive and poisoning-proof model aggregation for federated learning on heterogeneous data* (JPDC, 2025).

Published principle: give higher aggregation weight to local knowledge with higher inference loss; monitor historical inference-loss changes for anomalies; use Shapley values to locate detrimental updates and recover from poisoning.

Implementation here: active clients report their inference loss under the current global model. Softmax of inference loss forms value-sensitive weights. A relative increase in the active-client mean inference loss triggers a Monte-Carlo Shapley check; clients with negative Shapley contribution are suppressed for that aggregation. This adapts the published two-step idea to partial participation.

## FedSSV / MC-FedSSV
Source: *FedSSV: Client Contribution for Secure Federated Learning Aggregation Using Scaled Shapley Values* (IEEE TNSE, 2026).

Published rule used here:

- estimate per-round Shapley contribution using validation utility;
- if `SV_i < -0.01`, `Rep_i = exp(K * SV_i)`;
- otherwise `Rep_i = exp(SV_i)`;
- normalize reputations to obtain aggregation weights;
- default `K=1000`.

For scalability at 10–50 active clients, this package uses the paper's Monte-Carlo variant with 10 random permutations by default rather than exact `2^N` coalition enumeration.

## FedBHD2
FedBHD2 is the proposed research method, not a published baseline. Its implementation is defined in `fedbhd2/aggregators.py::fedbhd2_aggregate` and decomposes each update into beneficial and harmful vector components relative to a robust reference before aggregation.
