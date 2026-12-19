# Hybrid AI and  Mathematical Optimization  Enterprise Fleet Intelligence  Platform

# Fleet Intelligence
### Enterprise Logistics Intelligence & Fleet Optimisation Platform

**By Chaitanya Kumar Battula**

[View the visual project brochure](Fleet_Intelligence_Visual_Project_Glimpse_Professional_Edition_V2.pdf)

Fleet Intelligence brings logistics operations and decision-making into one application. The idea is simple: predict what is likely to happen, reason through the options and find better ways of using vehicles, people and resources.

It includes **22 trained ML models across 12 categories, 12 hybrid AI workbenches, 10 optimisation techniques and nine application modules**, supported by a Python/FastAPI application and a Terraform-based AWS deployment design.

## Working with the platform

The application opens with nine modules:

| Module | What it does |
|---|---|
| Master Data | Maintains customers, drivers, warehouses and vehicles. |
| Shipment Management | Registers and manages shipments through their lifecycle. |
| Fleet Management | Tracks vehicle availability, assignments and maintenance. |
| Machine Learning | Runs trained models against editable operational inputs. |
| Artificial Intelligence | Compares decisions using search, reasoning and planning algorithms. |
| Mathematical Optimisation | Solves routing, scheduling, cost and capacity problems. |
| Command Centre | Brings operational records, dispatch recommendations and ML advisory results together. |
| Analytics Centre | Presents shipment activity, fleet readiness and operational KPIs. |
| Engineering Centre | Provides access to model evidence, notebooks, reports and APIs. |

## Machine learning

The models cover these areas:

- **Travel and delivery:** travel time, travel-time uncertainty, traffic congestion, late-delivery risk, delivery failure and order cancellation.
- **Fleet condition and fuel:** fuel consumption, fuel anomalies, vehicle anomalies, breakdown risk, remaining useful life and fault diagnosis.
- **Planning and demand:** demand forecasting, depot workload, loading time and delivery-zone clustering.
- **Commercial and operational intelligence:** customer segmentation, carrier recommendation, shipment consolidation, route ranking, telemetry compression and dynamic fleet dispatch.

The models include Random Forest, XGBoost, CatBoost, LightGBM, Gradient Boosting, SVM, logistic and quantile regression, SARIMA, Holt-Winters, K-Means, DBSCAN, Isolation Forest, PCA and other specialised methods.

The application verifies and loads supplied trained models for inference. Model folders retain datasets, evaluation results, notebooks and engineering evidence.

## Hybrid AI

The hybrid workbenches use model evidence alongside road networks, business rules and operational constraints.

The 12 approaches cover A* Search, Bayesian Reasoning, Minimax with Alpha-Beta Pruning, Constraint Satisfaction, STRIPS Planning, Case-Based Reasoning, Genetic Algorithms, Ant Colony Optimisation, Multi-Agent Coordination, Rule-Based Expert Systems, Monte Carlo Tree Search and Fuzzy Logic.

For example, intelligent route planning uses predicted travel time as its search cost, reports the selected route, fuel estimate and deadline margin, and compares the result with Dijkstra's algorithm.

## Mathematical optimisation

The optimisation layer handles ten practical decision problems:

- Transportation cost and distribution network optimisation.
- Fleet selection, capacity planning and cargo loading.
- Capacitated vehicle routing and routing with delivery time windows.
- Driver and shift scheduling.
- Warehouse and depot location planning.
- Multi-objective optimisation and fleet planning under demand uncertainty.

The underlying methods include Linear and Mixed-Integer Linear Programming, CVRP, VRPTW, Constraint Programming, Minimum-Cost Flow, Multidimensional Knapsack, Capacitated Facility Location, Pareto/Epsilon Constraints and Two-Stage Stochastic Programming.

## Application and cloud engineering

FastAPI connects the application's business workflows, model inference and optimisation engines. Jinja2 templates provide the browser interface, while a local SQLite database stores operational records.

The Terraform package defines an AWS deployment in Mumbai (`ap-south-1`), including:

| Layer | Infrastructure |
|---|---|
| Network | Two availability zones, public and private subnets, Internet Gateway and two NAT Gateways |
| Application | EKS, two private EC2 worker nodes and an Application Load Balancer |
| Data | Multi-AZ RDS PostgreSQL and ElastiCache Redis |
| ML serving | SageMaker CPU inference endpoints for travel time and fuel consumption |
| Artefacts | S3 model storage and ECR container images |
| Security and monitoring | IAM, Systems Manager, Secrets Manager and CloudWatch |

Terraform and the deployment controller handle provisioning, image/model publication, application deployment and verification.

## Running locally

On Windows, install Python 3.12 and Google Chrome, then open CMD in the project root.

```cmd
Setup.cmd
Project_RUN.cmd
```

Setup prepares the environment and checks model files. The application opens at [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose a workbench, edit the sample inputs and run it. Review the result in the browser or download the available evidence.

For AWS deployment, refer to [the Terraform guide](TERRAFORM/README.md). Review the infrastructure plan, credentials and cost before provisioning resources.

## Repository layout

| Folder | Contents |
|---|---|
| `MODELS/` | ML model implementations, datasets, evaluations and notebooks |
| `SAVED_MODELS/` | Supplied trained model artefacts and metadata |
| `AI_MODELS/` | Hybrid algorithms, scenarios and engineering reports |
| `OPT_MODELS/` | Optimisation formulations, solver implementations and evidence |
| `WEB_APP/` | FastAPI application, templates, static files and tests |
| `DATA/` | Local operational database |
| `CODES/` | Project utility scripts |
| `RELEASE_EVIDENCE/` | Release notes and regression evidence |
| `TERRAFORM/` | AWS infrastructure modules and deployment tooling |

The repository includes 49 passing targeted V49 regression tests and eight passing offline cloud-package checks, along with model checksum verification. The sample scenarios use generated logistics data so that the workbenches can be explored and tested without exposing real customer or vehicle records.

## Technology stack

Python 3.12 · FastAPI · Jinja2 · NumPy · Pandas · scikit-learn · SciPy/HiGHS · XGBoost · CatBoost · LightGBM · statsmodels · SQLite · PostgreSQL · Redis · Docker · Kubernetes · AWS · Terraform · Pytest · Jupyter

