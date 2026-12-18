# AI_12 — Intelligent Logistics Contingency Planning
By CHAITANYA KUMAR BATTULA
V36 | Engineering evidence | Generated operating scenarios

## 1. Business problem and objective

Choose preparation and recovery strategies that minimise the maximum loss across permitted adverse scenarios. Unlike MCTS, the objective is worst-case loss, not expected loss.

## 2. Algorithm introduction and theory

Adversarial search models nature as a loss-maximising opponent. The game tree alternates MIN planner preparation, MAX disruption, MIN recovery response and MAX secondary delay. A ply is one decision level; search depth is four. Terminal states have a utility (negative loss) or equivalently a positive loss to minimise. Alpha is the lower bound of a MAX value; beta is the upper bound of a MIN value. Alpha-beta pruning cuts branches when alpha >= beta without changing the exact root value. Nature is an abstract stress scenario, not a malicious actor.

## 3. Mathematical foundations

V(s)=min V(child) at MIN nodes, max V(child) at MAX nodes; at terminal nodes L=preparation + time_weight×duration + fuel_weight×litres + late_weight×max(0,duration-deadline) + risk_weight×exposure. Hold incurs an authored hold loss plus preparation cost. Exposure is the ML05 probability scaled by an illustrative mitigation factor. Worst-case value is min_strategy max_event min_response max_delay L. No event likelihood weighting.

## 4. Operational data and variables

Generated shipment trip and vehicle health observations, allowed disruption set, spare/diversion availability, human safety hold, deadline and weights. Recovery delay and fuel multipliers are authored stress assumptions.

## 5. Participating ML models

| Model | Input observations | Output | Role |
| --- | --- | --- | --- |
| ML01 Random Forest | Distance, traffic, historical speed, departure, load, vehicle, weather, road | Travel minutes | Terminal duration and lateness |
| ML04 Gradient Boosting | Shared trip fields plus vehicle age and gradient | Fuel litres | Terminal fuel cost |
| ML05 Logistic Regression | Age, odometer, service interval, temperature, vibration, voltage, faults, weekly km, vehicle type | Breakdown probability | Illustrative exposure penalty, not event likelihood |

## 6. Typical inputs to the AI algorithm

| Parameter | Source | Purpose |
| --- | --- | --- |
| Preparation options | Operational resource availability | MIN root actions |
| Allowed events | Scenario input | MAX disruption branches |
| Recovery actions | Event and resource constraints | MIN recourse |
| Secondary delay | Policy input | MAX final branches |
| Travel duration | ML01 | Time and deadline loss |
| Fuel litres | ML04 | Fuel loss |
| Breakdown probability | ML05 | Exposure penalty |
| Loss weights, deadline, hold loss | Business policy | Terminal evaluation |
| Safety hold | Human input | Restricts all plans to hold |

## 7. Hybrid architecture and data flow

Validate shared observations → Three ML predictions → Four-ply game tree → Alpha-beta search → Exhaustive reference → Human review
The root strategy is selected by alpha-beta; exhaustive enumeration verifies the root value and produces exact strategy and response comparisons. No execution or training.

## 8. Working principle and pseudocode

```text
MIN node: iterate legal children; update best=min(best,child), beta=min(beta,best)
MAX node: update best=max(best,child), alpha=max(alpha,best)
Terminal: evaluate loss
If alpha >= beta: prune remaining siblings
Verify root value against independent nested enumeration
```

## 9. Worked example

Case 01: reserve_spare, worst event depot outage, worst loss 193.61; standard 197.06, prebook diversion 209.06, hold 240.00. ML01 predicts 29.83 minutes, ML04 7.70 litres, ML05 0.77% breakdown probability. These quantities feed the loss function. The alpha-beta search evaluates 41 of 69 possible terminal states (40.58% fewer); 19 cutoff events. Case 02 chooses prebook_diversion, 93.30; Case 03 chooses reserve_spare, 95.58.

## 10. Execution results and decision explanation

14 valid scenarios match exhaustive enumeration; one invalid distance is rejected. 20 new and 275 inherited web tests passed across five separate processes. Full inherited single-process attempt timed out; reruns in groups succeeded. Windows/browser click-through pending.

## 11. Performance, advantages and limitations

Time complexity worst case O(b^d); ideal ordering O(b^(d/2)); recursive depth-first auxiliary stack O(d) excluding stored tree/results. Branching varies and ordering affects pruning. The exhaustive verification adds work, and exactness applies only to the authored finite tree. No field-calibrated costs, route-level recovery inference, actual safety decision, or live dispatch.

## 12. Industrial applications

Depot disruption exercises, continuity planning, reserve capacity review and contingency decision support.

## Demonstration evidence

| Case | Scenario | Strategy | Worst loss | Evaluated / possible leaves |
|---|---|---|---:|---:|
| 01 | Normal contingency | reserve_spare | 193.61 | 41/69 |
| 02 | Road closure only | prebook_diversion | 93.30 | 11/14 |
| 03 | Vehicle breakdown only | reserve_spare | 95.58 | 10/14 |
| 04 | Depot outage only | standard | 175.69 | 11/14 |
| 05 | Severe congestion only | prebook_diversion | 93.30 | 15/20 |
| 06 | No spare vehicle | hold | 240.00 | 21/45 |
| 07 | No alternate road | hold | 240.00 | 15/41 |
| 08 | Tight deadline | hold | 240.00 | 26/69 |
| 09 | High fuel priority | hold | 240.00 | 21/69 |
| 10 | Older vehicle | reserve_spare | 194.84 | 41/69 |
| 11 | Invalid distance | Rejected | — | — |
| 12 | Safety hold | hold | 240.00 | 9/9 |
| 13 | No disruptions | standard | 45.45 | 7/7 |
| 14 | No recovery resources | hold | 240.00 | 12/23 |
| 15 | High health risk | standard | 203.98 | 39/69 |

## Release notes
The earlier BFS demo API is preserved; only its dashboard tile is replaced. Safety hold is a mandatory input; a discretionary hold is the tie-breaking root strategy. Recovery effects, costs and permitted events are authored assumptions. The exhaustive verifier shares the terminal loss function and legal action model: it verifies search, not their field validity. Alpha-beta search and exhaustive reporting both execute, so leaf savings do not imply end-to-end runtime savings. No production fleet actions. AI_1 revised Word report, AI_10 Word report and notebook execution remain pending. A complete terminology audit of previous AI pages remains pending.
