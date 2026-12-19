# Hybrid AI and  Mathematical Optimization  Enterprise Fleet Intelligence  Platform

## V49 — Current cumulative portfolio candidate
See V49_START_HERE.txt for installation. All nine home modules are included. Earlier release notes are historical. Full regression and Windows visual verification remain pending.

# FLEET INTELLIGENCE — V24
Enterprise Logistics Intelligence & Fleet Optimisation Platform

By CHAITANYA KUMAR BATTULA

## Windows installation and daily operation
1. Extract the complete ZIP to `D:\Fleet_Optimisation_Platform`. For an upgrade, back up the previous folder, especially `.venv`, local models and logs. Prefer a fresh folder or remove the obsolete root `Run_Project.cmd` from the earlier release after backup. Do not move an existing virtual environment to another folder.
2. Install Python 3.12 (with the Windows Python launcher) and Google Chrome if not already installed.
3. Double-click **Setup.cmd** once. It creates or reuses `.venv`, installs `requirements.txt`, checks dependencies and verifies the hashes of the 22 primary supplied artifacts. Internet is needed to install missing packages.
4. Double-click **Project_RUN.cmd**. It activates `.venv`, starts a loopback-only FastAPI server if necessary, checks readiness and launches Chrome at http://127.0.0.1:8000. There is no training or dependency installation in daily launch. The console is minimized/closed; the server logs to `LOGS/web_server.log`. Closing Chrome does not stop the server; use Task Manager to stop the specific Uvicorn Python process if needed. An existing V24 server is reused. Stop any running V23 Uvicorn server before launching V24. If port 8000 is occupied by a different server, the launcher reports failure.
5. Click Machine Learning on the enterprise dashboard, then a Model Card, review/edit sample inputs and click Execute Model. Use Home to return. Results are computed from supplied artifacts and may be downloaded as JSON. The Portfolio and Engineering Centre provide access to model evidence, charts, notebooks and Word reports.

## Scope and limitations
All 22 primary model artifacts and original model folders are preserved. The web app uses existing inference algorithms with model-specific adapters. Input defaults and most numeric ranges derive from complete held-out examples and observed ranges, not universal real-world limits. Forecasts start from the saved historical model endpoint, not today's date. ML18 needs its bundled ratings reference data; ML17 uses mined rules. ML19 accepts 2–20 routes via API, with three editable alternatives in UI. No batch CSV upload in V23. No authentication, external deployment, operational database, live data, or field validation. The models use programmatically generated operational data. Advisory and experimental limitations are displayed in the workbench. Only load trusted supplied artifacts.

## Verification
46 web tests passed in Linux/Python 3.13.5 with one LightGBM feature-name warning and an XGBoost interpreter shutdown cleanup warning. Actual Windows CMD, Python 3.12 runtime and browser rendering/click-through remain unverified; Chromium navigation was blocked by the build environment. The six-column CSS is designed for a 1366×768 laptop, not a verified fit. See DOCUMENTATION/V23_RELEASE_NOTES.md. Original development scripts remain in subdirectories for reproducibility but are not exposed through the root launcher.

## V24 initial Traditional AI release
The new 3 × 3 home has three active modules: Machine Learning, Artificial Intelligence and Engineering Centre. Six future modules are disabled. The ML dashboard is now `/ml` and sorted A–Z. AI workbenches are at `/ai`; all 12 operate on bounded, illustrative logistics scenarios. No additional Python dependencies or training are needed. See DOCUMENTATION/V24_RELEASE_NOTES.md for current scope and verified tests.


## V26_AI_2
Second hybrid AI workbench: fleet maintenance decision support. See DOCUMENTATION/V26_AI_2_RELEASE_NOTES.md. 102 web tests passed; local Windows/browser verification pending.

## V27_AI_3
Third hybrid workbench: shipment priority. See DOCUMENTATION/V27_AI_3_RELEASE_NOTES.md. Stop server with Ctrl+C before replacing files, retain existing .venv, run Project_RUN.cmd. No Setup rerun needed if dependencies unchanged.

## V28_AI_4
Constraint satisfaction for driver/vehicle assignment, two supplied ML models, 13 scenarios, executed evidence notebook and Word report. All four hybrid workbenches include Execute Hybrid AI, Reload Demo Data, and Explain AI Algorithm. Explanation pages identify actual AI inputs and separate advisory outputs. Stop server with Ctrl+C before replacing files; preserve the existing .venv in place. Setup.cmd upgrades pip and installs dependencies only when needed; Project_RUN.cmd retains the server console for Ctrl+C. No new dependencies or training. See DOCUMENTATION/V28_AI_4_RELEASE_NOTES.md.

## V29_AI_5
# V29_AI_5 — STRIPS planning
15 scenario acceptance tests; 14 valid scenarios independently checked. 151 web tests passed (Linux Python 3.13), 17 inherited LightGBM feature-name warnings and XGBoost interpreter cleanup warning. No dependency or CMD changes. Models ML01 and ML13 contribute action costs. Generated operational data; sequential one-shipment planner; no real execution, field validation, parallel steps or dynamic rescheduling. Windows and browser click-through pending. AI_1 revised Word report still pending.

## V30_AI_6 — Current release
Case-based logistics disruption support: 72 generated historical cases, 19 executable demos, controlled ML-only comparisons, report, notebook and explanation page. Apply the update patch only to V29_AI_5. Preserve .venv and both CMD files. See DOCUMENTATION/V30_AI_6_RELEASE_NOTES.md.

## V31 AI_7 — Intelligent Fleet Resource Allocation
Genetic Algorithm with ML01 Random Forest travel time and ML04 Gradient Boosting fuel, assigning multiple dedicated sequential trips per available vehicle within payload and shift limits. Configurable fuel/time weights, 15 demo cases, exact enumeration on up to seven trips and greedy baseline, convergence chart, editable inputs, explanation page and engineering evidence. Apply V31 patch only over V30_AI_6. No new dependencies or training. See DOCUMENTATION/V31_AI_7_RELEASE_NOTES.md and included test evidence. All data and predicted outcomes are illustrative, not field validation.

## V32 AI_8 — Intelligent Multi-Stop Delivery Optimisation
Ant Colony Optimisation with supplied ML01 travel-time and ML04 fuel predictions. Single-vehicle depot-return tours, directed closures, payload and shift checks; 15 scenarios, exact enumeration through seven stops, nine-stop heuristic comparison. Apply only over V31_AI_7; no new dependencies. See DOCUMENTATION/V32_AI_8_RELEASE_NOTES.md and V32_TEST_EVIDENCE.txt.

## V36_AI_12 — Hybrid AI milestone
All 12 Hybrid AI workbenches and 22 supplied ML models are exposed by the enterprise dashboard. AI_12 implements finite Minimax search with Alpha-Beta Pruning and three supplied ML models. See `AI_MODELS/AI_12/AI_12_Engineering_Report.md` for theory, actual results and limitations. Stop the server with Ctrl+C before upgrading, keep the existing `.venv` in place, and run `Project_RUN.cmd`. No new dependencies. For a fresh installation run Setup.cmd once before Project_RUN.cmd. All 295 web tests passed across five separate processes; local Windows/browser verification remains pending. This is an engineering prototype, not a field-validated production service. Mathematical Optimisation and enterprise integration are subsequent phases.

## V46 cumulative candidate
See RELEASE_EVIDENCE/V49/Historical_V46_START_HERE.txt for historical installation instructions and RELEASE_EVIDENCE for verification. Earlier release notes below/above are historical.
