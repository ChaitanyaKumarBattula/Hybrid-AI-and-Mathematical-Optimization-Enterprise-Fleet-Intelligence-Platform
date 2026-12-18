# ML02 — Late Delivery Risk Prediction
## XGBoost Classifier
By CHAITANYA KUMAR BATTULA

Part of the Enterprise Logistics Intelligence and Fleet Optimisation Platform. AI-assisted engineering; review and independent reproduction recommended.

The classifier estimates deadline risk at dispatch. Data are programmatically generated operational simulation records, derived from the included ML01 trip data. No commercial validation is claimed. The local dataset is complete for training; regeneration uses the sibling ML01 records. All inputs and metrics are described in the executed notebook. Actual elapsed time and travel outcomes are excluded from predictors.

Use root Run_Project.cmd options 10–13 for ML02. Or, from this directory using the shared environment Python, run `python engine.py train --source local`, `python engine.py verify --source local`, and `python build_notebook.py`. To verify supplied artifacts, run `python engine.py verify --source supplied`. Regeneration (`python engine.py generate`) replaces data; do not use it on modified upstream data if retaining supplied model evidence. Only load trusted artifacts.

Threshold selection maximises validation F1. Probability calibration is diagnostic only. Real operational cost thresholds and commercial validation are pending. No web integration yet.
