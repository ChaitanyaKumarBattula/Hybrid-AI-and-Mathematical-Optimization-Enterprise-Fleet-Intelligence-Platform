# ML05 — Vehicle Breakdown Risk
**By CHAITANYA KUMAR BATTULA**

Logistic regression on 25,000 generated weekly inspection records covering 500 fictional vehicles. Predicts next-seven-day breakdown probability. Shared root environment; module has its own data, engine, notebook, results and tests. From this directory run the root environment Python with `engine.py generate`, `engine.py train --source local`, `engine.py verify --source local`, or `build_notebook.py`. Supplied model verification uses `--source supplied`. Local training never overwrites supplied artifacts. See the notebook for assumptions, calibration, threshold and statistical investigations. No commercial validation; low predicted risk does not certify roadworthiness. AI-assisted development.
