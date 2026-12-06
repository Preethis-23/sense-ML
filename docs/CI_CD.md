# SenseML CI/CD Pipeline Documentation 🚀

This document details the Linux-based Continuous Integration and Continuous Delivery (CI/CD) implementation for SenseML via **GitHub Actions**.

---

## 🛠️ Pipeline Architecture Overview

The CI/CD pipeline is defined in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and runs on **Ubuntu Linux (`ubuntu-latest`)**. It automatically validates all code contributions to ensure code quality, test coverage, and container build integrity before merging.

```
       [ Git Push / Pull Request ]
                   │
                   ▼
       ┌───────────────────────┐
       │     GitHub Actions    │
       │   (ubuntu-latest)     │
       └───────────┬───────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
┌──────────────────┐   ┌──────────────────────────┐
│   Job 1: test    │   │   Job 2: docker-build    │
├──────────────────┤   ├──────────────────────────┤
│ • actions/checkout│   │ • actions/checkout       │
│ • Python 3.11    │   │ • docker/setup-buildx    │
│ • pip cache      │   │ • Multi-stage Dockerfile │
│ • apt libpq-dev  │   │ • Container Smoke Test   │
│ • pytest (23/23) │   │                          │
└────────┬─────────┘   └─────────────▲────────────┘
         │                           │
         └──────── (needs: test) ────┘
```

---

## ⚙️ Trigger Configuration

The workflow triggers automatically on:
- **`push`**: Any commits pushed to `master` or `main` branches.
- **`pull_request`**: Any pull requests opened or updated against `master` or `main`.

### Concurrency Control
```yaml
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```
If a developer pushes multiple commits in rapid succession, obsolete in-progress CI runs are automatically cancelled to save CI minutes and avoid resource contention.

---

## 🔬 Workflow Jobs Breakdown

### Job 1: `test` (Automated Test Suite Execution)
* **Runner Environment**: `ubuntu-latest`
* **Python Environment**: Python 3.11 with pip dependency caching (`actions/setup-python@v5`).
* **System Libraries**: Installs `build-essential` and `libpq-dev` via `apt-get` for PostgreSQL binary driver compatibility.
* **Test Execution**:
  ```bash
  pytest -v --tb=short
  ```
  Runs the 23-test suite covering:
  - Dataset ingestion and validation (`tests/test_datasets.py`)
  - Statistical profiling, quality evaluation, and task detection (`tests/test_analysis.py`)
  - JWT authentication and token security (`tests/test_auth.py`)
  - Background training job dispatch and leaderboard generation (`tests/test_training.py`)
  - Batch predictions, pipeline download, and code export (`tests/test_predictions.py`)

### Job 2: `docker-build` (Docker Image Build & Smoke Test Validation)
* **Runner Environment**: `ubuntu-latest`
* **Dependency**: Requires `needs: test` to succeed first.
* **Build Step**:
  ```bash
  docker build -t senseml:latest -f Dockerfile .
  ```
  Validates that the multi-stage build (`builder` stage installing wheels $\rightarrow$ `runner` stage with minimal slim footprint) completes with zero compile or dependency resolution errors.
* **Smoke Test Validation**:
  ```bash
  docker run --rm senseml:latest python -c "from api.main import app; print('SenseML FastAPI application container initialized successfully!')"
  ```
  Ensures that the built container starts up cleanly, resolves all imports, and can initialize the FastAPI application.

---

## 📋 Security & Compliance Note
* **Cloud Deployment**: Per security requirements, automated deployment to cloud environments (e.g. AWS, GCP, Azure, or Kubernetes clusters) is **not enabled** without explicit authorization.
* **Status**: The pipeline configuration is stored in `.github/workflows/ci.yml`. Workflow execution history on GitHub will populate upon pushing this commit to the remote repository (`origin/master`).
