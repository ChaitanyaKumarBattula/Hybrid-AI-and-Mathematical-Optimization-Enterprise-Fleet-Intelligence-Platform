# ML15 — Depot Workload Forecasting
By CHAITANYA KUMAR BATTULA

Three Holt-Winters models forecast daily depot order counts. The included data are programmatically generated allocations of ML03 order totals. `python engine.py train --source local` independently trains without overwriting supplied artifacts. `python engine.py verify --source local` verifies saved forecasts. `python build_notebook.py` executes the notebook. Four validation origins select configuration; seven-day rolling forecasts evaluate performance; final deployment models refit on all known observations. No commercial validation, forecast intervals or 28-day evaluation. Trusted artifacts only. Windows execution pending.
