# AI_11 — Intelligent Dynamic Fleet Dispatch
By CHAITANYA KUMAR BATTULA
V35_AI_11 | Engineering evidence | Generated operational data

## Problem
Choose how many idle identical vehicles to dispatch now, reserving capacity for uncertain future urgent arrivals.

## Theory
UCT explores action choices and samples chance transitions; rollouts use a local penalty-versus-fuel heuristic; urgent jobs receive precedence. Identical states share statistics. Visits determine the selected root action. Unlike trained Q-learning, this performs online planning for the current finite horizon.

## Math
Minimise expected cumulative fuel cost + waiting cost + terminal backlog penalty. UCT minimises mean cost minus exploration bonus proportional to sqrt(log(parent visits)/action visits).

## Operational
Generated routine and urgent backlog, vehicle return slots, Bernoulli urgent batch arrivals, horizon and cost weights.

## Flow Note
Exact reference is evaluated separately from selection; it does not guide search.

## Code
Build root state
Sample actions with UCT
Sample arrivals
Roll out and backpropagate cost
Select most visited root action
Compare exact Bellman expected costs

## Example
Case 01 dispatches 3 now. Case 04 dispatches 1 and reserves 2; predicted trip duration rises from 29.83 to 85.21 min. Exact root-action costs: 214.01 versus greedy full-policy cost 351.60.

## Results
15 scenarios, including no vehicles, invalid inputs, and busy vehicles. Root action regret is explicitly reported; cases 12 and 15 are suboptimal. The exact continuation value is not a measured MCTS policy cost.

## Limits
Identical vehicles and trip observations; urgent/routine priority classes; fixed trip predictions, no real dispatch, no job-specific deadlines or calibrated demand forecast. Objective is dispatch queue cost, not completed deliveries; trips may finish beyond horizon. Costs are illustrative and exact reference only verifies this model. MCTS can be suboptimal.

## Industry
Rolling-horizon depot dispatch and capacity planning.

## Typical Inputs to the AI Algorithm
| Input | Source | Purpose |
|---|---|---|
| Backlog and vehicle return slots | Operations | State |
| Arrival probability and batch | Illustrative policy | Chance transitions |
| Horizon and slot duration | Policy | Finite decision horizon |
| Trip duration | ML01 | Vehicle occupancy |
| Fuel litres | ML04 | Action cost |
| Waiting and terminal penalties | Policy | Objective |
| Seed and iterations | Search configuration | Reproducibility |

## Demonstrations
| Case | Dispatch | Idle reserved | Trip min | Fuel L | Root regret |
|---|---:|---:|---:|---:|---:|
| 01 | 3 | 0 | 29.83 | 7.70 | 0.00 |
| 02 | 3 | 0 | 29.83 | 7.70 | 0.00 |
| 03 | 3 | 0 | 29.83 | 7.70 | 0.00 |
| 04 | 1 | 2 | 85.21 | 8.88 | 0.00 |
| 05 | 0 | 3 | 29.83 | 7.70 | 0.00 |
| 06 | 3 | 0 | 29.83 | 7.70 | 0.00 |
| 07 | 0 | 0 | 29.83 | 7.70 | 0.00 |
| 08 | 0 | 3 | 29.83 | 7.70 | 0.00 |
| 09 | 1 | 0 | 29.83 | 7.70 | 0.00 |
| 10 | 3 | 0 | 29.83 | 7.70 | 0.00 |
| 11 | Rejected | — | — | — | — |
| 12 | 1 | 2 | 29.83 | 7.70 | 21.20 |
| 13 | 1 | 0 | 29.83 | 7.70 | 0.00 |
| 14 | 3 | 0 | 29.83 | 8.13 | 0.00 |
| 15 | 2 | 1 | 29.83 | 7.70 | 8.00 |

## Validation
20 new and 255 inherited tests passed across three processes (57 + 117 + 101). 35 inherited LightGBM feature-name warnings and two XGBoost shutdown warnings were observed. Notebook executed. Linux Python 3.13; Windows and browser click-through pending.
12 of 14 valid scenarios match the independently computed exact best root action. Cases 12 and 15 have regret 21.20 and 8.00 cost units respectively. The independent optimal-continuation reference is not a measured long-run MCTS policy value.
AI_10 Word report and its own notebook execution remain pending; the V34 inherited regression suite has now passed in this release.
