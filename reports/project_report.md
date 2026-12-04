# SCSE3040 MLOps Mini-Project Report
## MP138 — ATM Cash Demand Prediction (Patna Cooperative Bank)

---

| Metadata | Details |
| :--- | :--- |
| **Course** | SCSE3040 — MLOps |
| **Project Code** | MP138 |
| **Group ID** | G053 |
| **Faculty** | Avantika Saklani (Batch 74) |
| **Repository** | [https://github.com/AnesthesiaProvider/G053_MP138](https://github.com/AnesthesiaProvider/G053_MP138) |

### Group Members & Responsibilities

| Enrolment No. | Name | Role | Primary Ownership |
| :--- | :--- | :--- | :--- |
| **S24CSEU2799** | Amit Bhardwaj | Data & DVC Lead | DVC setup, 7-issue data audit, cleaning logic (`src/atm_demand/data.py`) |
| **S24CSEU2785** | Ansh Sharma | Model & MLflow Lead | Experiment tracking, 5-fold CV, MLflow Registry (`src/atm_demand/train.py`, `mlflow.db`) |
| **S24CSEU2769** | Rakesh Kumar | Service & Docker Lead | FastAPI service, Pydantic rules, JSON logging, `Dockerfile`, `pytest` suite |
| **S24CSEU2792** | Aditya Srivastava | Ops, K8s & Monitoring Lead | PSI drift monitoring, v2 retraining, CI workflow, Kubernetes manifests, holdout predictions |

---

## 1. Executive Summary

Patna Cooperative Bank replenishes its ATM network every evening and requires accurate next-day withdrawal forecasts (`withdrawal_thousand_rs`, in thousand rupees) to minimize both cashout events and idle cash holding costs. This project implements a complete, reproducible, production-oriented MLOps pipeline for this regression task, evaluated using **Mean Absolute Error (MAE)**.

Key outcomes achieved across the pipeline:
1. **Data Quality Remediation:** Programmatically audited `data/raw/train.csv` (1,049 raw rows) against all seven failure modes, identifying and fixing **4 data issues** (unit mixup, sentinel values, duplicate rows, and 10× target typos) to yield 1,000 clean training records.
2. **Experiment Tracking & Registry:** Tracked candidate Ridge regression models in SQLite-backed MLflow (`sqlite:///mlflow.db`) with cryptographic SHA-256 dataset lineage (`data_sha256`), achieving a 5-fold CV MAE of **30.91** ($R^2 = 0.954$).
3. **Drift Detection & Automated Retraining:** Detected severe covariate shift in `nearby_shops` (**PSI = 3.7835**) and degraded performance in the `Highway` segment (**MAE = 291.28**) on `later.csv`. Retraining v2 on cleaned `train.csv` plus the earliest 70% of `later.csv` reduced check-set MAE from **132.865** to **95.5116** (**28.11% improvement**), satisfying the client's $\ge 10\%$ promotion rule and promoting v2 to `@champion`.
4. **Production Deployment & CI:** Delivered a FastAPI microservice (`app/main.py`) with an interactive demo dashboard (`GET /`), strict Pydantic `422` validation rules, structured JSON stdout logging, Docker packaging (`mp138-api:1.0`), Kubernetes manifests (`3` replicas with readiness/liveness probes), and an automated GitHub Actions CI pipeline (`11/11` tests passing).

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Raw CSVs<br/>(DVC Tracked)"] --> B["Data Audit & Cleaning<br/>src/atm_demand/data.py"]
    B --> C["Model Training & CV<br/>src/atm_demand/train.py"]
    C --> D["MLflow SQLite Registry<br/>mlflow.db (@champion)"]
    B --> E["Drift & Retraining<br/>src/atm_demand/monitor.py"]
    E --> D
    D --> F["Holdout Inference<br/>predictions/holdout_predictions.csv"]
    D --> G["FastAPI Service & UI<br/>app/main.py (:8000)"]
    G --> H["Docker (mp138-api:1.0)<br/>& K8s (3 Replicas)"]
```

---

## 3. Data Versioning & Quality Audit

### 3.1 Dataset Inventory & DVC Fingerprints

Raw datasets are excluded from Git via `.gitignore` and `data/raw/.gitignore` and versioned with DVC pointers under `data/raw/`:

| File | Rows | Columns | Size (Bytes) | MD5 (`.dvc`) | Purpose |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `data/raw/train.csv` | 1,049 | 11 | 70,215 | `27397bcb1ee21f8bf1980026779c76db` | Jan–Jun 2026 training data (messy) |
| `data/raw/later.csv` | 300 | 11 | 19,886 | `8d83b5f283a2af242d86a1cf01aebf89` | Jul–Aug 2026 production data (clean) |
| `data/raw/holdout_features.csv` | 250 | 10 | 15,121 | *(committed)* | Sep 2026 unlabeled evaluation features |

- **SHA-256 of `data/raw/train.csv`:** `7fde2f9ef50a6e875164eb1567ac990e454a16cab6719a58b69a37e3b8effdb9`

### 3.2 Seven-Point Data Audit (`detect_data_issues` & `findings.yaml`)

Implemented in [src/atm_demand/data.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/src/atm_demand/data.py), each of the seven handbook checks was executed programmatically:

| # | Anomaly Type | Present | Evidence / Details | Remediation in `clean_training_data()` |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `leaking_column` | **No** | All non-target columns in `train.csv` exist in `holdout_features.csv`. | None required. |
| 2 | `unit_mixup` | **Yes** | `avg_ticket_rs` for `area == "Highway"` recorded in thousands (mean `2.85` vs `~2800`, `factor: 0.001`). | Multiply `Highway` values `< 100.0` by `1000.0`. |
| 3 | `sentinel_value` | **Yes** | `other_atms_1km` contains `-999` in **51** rows. | Replace `-999` with `NaN`; median-impute inside sklearn `Pipeline`. |
| 4 | `duplicate_rows` | **Yes** | **49** exact duplicate rows (`df.duplicated().sum() == 49`). | Drop duplicates (`1,049 → 1,000` rows). |
| 5 | `stuck_sensor` | **No** | No long consecutive date streaks of constant readings. | None required. |
| 6 | `target_typos` | **Yes** | **15** rows with `withdrawal_thousand_rs > 4000` (4,474–9,445 vs normal max 1,094.5). | Divide values `> 4000.0` by `10.0`. |
| 7 | `spelling_variants` | **No** | `atm_type` (`standalone`, `bank_branch`, `mall`) and `area` (`Residential`, `Highway`, `Market`) match `later.csv`. | None required. |

---

## 4. Modeling & MLflow Experiment Tracking

### 4.1 Preprocessing & Model Selection Rationale

The modeling pipeline (`build_pipeline` in [src/atm_demand/data.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/src/atm_demand/data.py)) combines:
- **Numeric features** (`nearby_shops`, `days_to_salary`, `footfall_index`, `distance_to_market_km`, `avg_ticket_rs`, `other_atms_1km`): `SimpleImputer(strategy="median")` → `StandardScaler()`.
- **Categorical features** (`atm_type`, `area`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
- **Regressor:** `Ridge` regression.

**Why Ridge over tree ensembles?** Exploratory benchmarking showed a strong linear signal ($R^2 = 0.9537$). Because `nearby_shops` shifts beyond the training range in `later.csv` (mean `60.54` → `117.63`), tree models (`RandomForestRegressor`, `GradientBoostingRegressor`) fail to extrapolate (`later.csv` MAE `192.35` and `187.85`), whereas linear Ridge extrapolates cleanly (`later.csv` MAE `134.61`).

### 4.2 MLflow Tracking & Registry (`sqlite:///mlflow.db`)

- **Experiment Name:** `mp138_cash_demand_experiment`
- **Registered Model:** `mp138_atm_cash_demand`
- **Every run logs:** `data_sha256`, `model_type`, `alpha`, `mae` / `cv_mae`, and the serialized model (`serialization_format="cloudpickle"`).

| Candidate Run | Regularization (`alpha`) | 5-Fold CV MAE |
| :--- | :---: | :---: |
| `Ridge_alpha_0.1` (**Best v1**, Run `38cf20f8f3264a9781ad19ab5bdeb4f5`) | `0.1` | **30.9077** |
| `Ridge_alpha_1.0` | `1.0` | 30.9110 |
| `Ridge_alpha_10.0` | `10.0` | 31.0305 |

---

## 5. Drift Monitoring, Fairness Slice & Retraining

Implemented in [src/atm_demand/monitor.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/src/atm_demand/monitor.py):

### 5.1 Population Stability Index (PSI, 10 Quantile Bins)

| Numeric Feature | PSI (`train` vs `later`) | Interpretation |
| :--- | :---: | :--- |
| **`nearby_shops`** | **3.7835** | **Most drifted feature** (major shift, $\text{PSI} \gg 0.25$) |
| `other_atms_1km` | 0.0703 | Stable |
| `footfall_index` | 0.0553 | Stable |
| `avg_ticket_rs` | 0.0263 | Stable |
| `days_to_salary` | 0.0159 | Stable |
| `distance_to_market_km` | 0.0068 | Stable |

### 5.2 Group-Level Performance (`v1` on `later.csv`)

| Area Group | v1 MAE | Status |
| :--- | :---: | :--- |
| **`Highway`** | **291.2767** | **Worst-served group** |
| `Market` | 61.3316 | Moderate error |
| `Residential` | 45.9611 | Best-served group |

### 5.3 Retraining & Promotion Decision

`later.csv` was sorted chronologically by `date` and split **70% / 30%** (210 / 90 rows). Model **v2** was trained on cleaned `train.csv` + the first 70% of `later.csv` and evaluated on the held-out last 30%:
- **`mae_v1_on_check`:** `132.8650`
- **`mae_v2_on_check`:** `95.5116`
- **Relative MAE Reduction:** **28.11%** (exceeds the client's $\ge 10\%$ promotion threshold)
- **Decision:** **`promote`** → `@champion` alias updated to the retrained v2 model and exported to [models/model.joblib](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/models/model.joblib).

### 5.4 Final Holdout Predictions

Generated via [src/atm_demand/evaluate.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/src/atm_demand/evaluate.py) using the `@champion` model and saved to [predictions/holdout_predictions.csv](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/predictions/holdout_predictions.csv):
- **250 rows**, exact columns `record_id,prediction`, `0` missing values, `record_id` order verified against `data/raw/holdout_features.csv`.

---

## 6. Prediction Service, Containerization, Kubernetes & CI

### 6.1 FastAPI Service & Interactive Dashboard ([app/main.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/app/main.py), [app/dashboard.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/app/dashboard.py))

- `GET /`: Interactive web dashboard for live viva demonstrations (health status, preset test cases, validation rule demos, and pipeline KPIs).
- `GET /health`: Returns `{"status": "ok", "model_loaded": true, "version": "1.0"}`.
- `POST /predict`: Accepts the 8 required features and enforces the client's two schema rules via Pydantic `Field`:
  1. `nearby_shops: int = Field(..., le=250)` → rejects `> 250` with **HTTP 422**.
  2. `distance_to_market_km: float = Field(..., ge=0.0)` → rejects `< 0` with **HTTP 422**.
- **Structured Logging:** `JSONLogFormatter` emits one single-line JSON log per prediction to `stdout` (without PII).

### 6.2 Docker & Kubernetes Specifications

| Component | Configuration | File |
| :--- | :--- | :--- |
| **Docker Image** | `python:3.12-slim`, `pip install -r requirements.txt` before code copy, `EXPOSE 8000`, `mp138-api:1.0` | [Dockerfile](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/Dockerfile) |
| **K8s Deployment** | Name `mp138-api`, **3 replicas**, port `8000`, readiness probe (`5s` delay) & liveness probe (`20s` delay) on `/health` | [k8s/deployment.yaml](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/k8s/deployment.yaml) |
| **K8s Service** | Name `mp138-svc`, selector `app: mp138-api`, port `80` → `targetPort: 8000` | [k8s/service.yaml](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/k8s/service.yaml) |

### 6.3 Automated Testing & CI ([.github/workflows/ci.yml](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/.github/workflows/ci.yml))

- CI triggers on `push` and `pull_request` to `main`/`master`, installs pinned dependencies from [requirements.txt](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/requirements.txt), and runs `pytest -v`.
- All **11 unit and integration tests** pass using synthetic in-memory data (independent of DVC-ignored CSVs):
  - [tests/test_api.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/tests/test_api.py) (6 tests: dashboard, health, prediction, rule 1, rule 2, missing fields)
  - [tests/test_data.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/tests/test_data.py) (3 tests: data cleaning, 7-issue detection, PSI calculation)
  - [tests/test_model.py](file:///c:/Users/anshs/Documents/c++%20code/G053_MP138/tests/test_model.py) (2 tests: pipeline fit/predict, joblib serialization)

---

## 7. Quick Reproduction Commands

```bash
# Run full test suite
pytest -v

# Execute training, monitoring/retraining, and holdout prediction
python -m src.atm_demand.train
python -m src.atm_demand.monitor
python -m src.atm_demand.evaluate

# Launch MLflow UI and FastAPI service
mlflow ui --backend-store-uri sqlite:///mlflow.db
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
