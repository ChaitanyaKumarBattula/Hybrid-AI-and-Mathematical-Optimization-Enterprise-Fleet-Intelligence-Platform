# AI_10 — Intelligent Shipment Risk Assessment
By CHAITANYA KUMAR BATTULA

## Problem
Combine scenario risk priors and an independent report to assess joint shipment risks.

## Theory
Four Bernoulli risk nodes feed an alert evidence node. Enumerate all 16 assignments and normalise likelihood-weighted priors.

## Math
P(x|e)=P(e|x)P(x)/sum_x P(e|x)P(x). P(x) is a product of four independent Bernoulli priors. Alert likelihood by adverse-event count: 0.05, 0.55, 0.75, 0.90, 0.97. Clear is the complement; unknown has likelihood 1.

## Operational
Editable generated observations; shared vehicle, route, traffic and weather inputs checked for consistency. Independent report and safety hold.

## Flow Note
No model retraining. Shared observations checked; independent priors and report conditional independence are illustrative assumptions.

## Code
Validate inputs\nInfer four model probabilities\nEnumerate 16 states\nMultiply prior by report likelihood\nNormalise\nSum marginals and multiple-event probability\nApply review policy and safety override

## Example
Case 01: any-event scenario probability 73.18%; case 02 alert updates it to 97.16%, case 03 clear updates it to 51.70%.

## Results
15 cases: 13 valid, 2 rejected. Exact enumeration checked with analytical complement. See recorded results.

## Limits
No common prediction horizon or joint calibration. Independent priors and alert likelihoods are illustrative. Report must be independent of inputs conditional on events; otherwise evidence may be double counted. No causal or field risk claim. Human review only.

## Industry
Shipment exception review, customer contact prioritisation and risk triage.

## Participating models
ML02 XGBoost Classifier | distance_km, traffic_index, historical_speed_kph, departure_hour, load_fraction, available_minutes, stops_before, loading_delay_minutes, vehicle_type, weather, road_type | Probability | late_delivery scenario prior
ML05 Logistic Regression | age_years, odometer_km, days_since_service, engine_temp_c, vibration_mm_s, battery_voltage, fault_count, weekly_km, vehicle_type | Probability | breakdown scenario prior
ML09 CatBoost Classifier | distance_km, traffic_index, departure_hour, weather, road_type, vehicle_type, prior_failed_fraction, address_quality, appointment_confirmed, delivery_channel, parcel_weight_kg | Probability | first_attempt_failure scenario prior
ML14 LightGBM Classifier | order_value_inr, promised_wait_hours, prior_cancel_fraction, stock_availability, distance_km, order_hour, customer_tenure_days, payment_confirmed, channel, payment_method, priority | Probability | cancellation scenario prior

## AI inputs
Four event probabilities | Supplied ML models | Bernoulli scenario priors
Independent report | Operational evidence | Condition posterior
Alert likelihood table | Authored policy | Likelihood by count
Safety hold | Human input | Override
Review thresholds | Authored policy | Prioritise human review

## Actual demonstration evidence
AI_10 — Bayesian shipment risk assessment
Generated operational cases; probabilities illustrative, not calibrated.
01 Reference shipment: No additional report | INTERVENTION_REVIEW | any 73.18% | multiple 25.59%
02 Escalation received: Positive independent report | INTERVENTION_REVIEW | any 97.16% | multiple 41.75%
03 All-clear report: Negative independent report | INTERVENTION_REVIEW | any 51.70% | multiple 11.11%
04 Peak traffic: Change shared traffic and speed | ESCALATE_REVIEW | any 98.02% | multiple 64.19%
05 Tight delivery deadline: Less available travel time | ESCALATE_REVIEW | any 99.79% | multiple 62.34%
06 Vehicle health warning: Change health observations | ESCALATE_REVIEW | any 99.85% | multiple 69.07%
07 Poor address: Address quality and failed history | INTERVENTION_REVIEW | any 95.17% | multiple 39.35%
08 Confirmed appointment: Customer appointment confirmed | INTERVENTION_REVIEW | any 59.55% | multiple 17.05%
09 Stock shortage: Reduced stock availability | INTERVENTION_REVIEW | any 76.15% | multiple 30.60%
10 Payment pending: Payment confirmation removed | INTERVENTION_REVIEW | any 76.08% | multiple 30.47%
11 Combined disruptions: Traffic, health, stock and address | ESCALATE_REVIEW | any 100.00% | multiple 99.59%
12 Safety hold: Explicit human safety hold | SAFETY_HOLD | any 73.18% | multiple 25.59%
13 Missing independent report: Unknown report; no evidence update | INTERVENTION_REVIEW | any 73.18% | multiple 25.59%
14 Invalid distance: Reject invalid shared distance | Invalid distance_km; expected 0.1 to 150
15 Conflicting vehicle observations: Reject inconsistent shared observations | Shared vehicle/distance mismatch

## Verification
20 AI_10 tests passed; full inherited regression pending. 18 LightGBM feature-name warnings and inherited shutdown warning observed. Windows browser verification pending.

Notebook execution attempted but timed out; notebook supplied unexecuted. Legacy graph API retained; AI02 dashboard tile repurposed for AI_10. Full inherited regression and clean patch application tests pending.

Focused regression: 64 passed including 20 new and 44 inherited tests.
