# ML07 Delivery Zone Clustering
By CHAITANYA KUMAR BATTULA

DBSCAN uses geographic coordinates in radians and Haversine distance. From this folder with root environment active: `python engine.py train --source local`, `python engine.py verify --source local`, `python build_notebook.py`. Dataset generator: `python engine.py generate` (regenerates CSVs). Supplied artifact verification: `python engine.py verify --source supplied`. Data are programmatically generated fictional stops, not commercial observations. DBSCAN has no native predict; nearest training core assignment is an explicit adapter. K-means has higher reference ARI; DBSCAN is useful for abstention. No road connectivity or capacity validation.
