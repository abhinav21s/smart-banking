# Smart Banking – Transaction Risk Classification

An end-to-end banking transaction risk classification system. Generates synthetic transactions, stores them in MongoDB, trains four ML models, predicts risk in real-time, and displays results through an interactive Streamlit dashboard.

---

## Architecture

```
data_api  (port 8001)  →  MongoDB  ←  ml_pipeline (trainer)
                               ↓
ml_api    (port 8002)  ←  loads model artifacts
                               ↓
dashboard (port 8501)  →  calls both APIs
mlflow    (port 5000)  ←  receives experiment logs from trainer
```

---

## Prerequisites

- Python 3.11+
- MongoDB running locally (or change `MONGO_URI` in `.env`)
- Docker + Docker Compose (for the Docker path)

---

## Environment Variables

All config lives in `.env`. The defaults work for local development without any changes.

| Variable | Default | Purpose |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection. Change for remote/cloud Mongo. |
| `MONGO_DB` | `banking_db` | Database name |
| `DATA_API_URL` | `http://localhost:8001` | Used by the dashboard to call the Data API |
| `ML_API_URL` | `http://localhost:8002` | Used by the dashboard to call the ML API |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Where MLflow logs are sent |
| `MODEL_PATH` | `models/best_model.pkl` | Where the trained model is saved and loaded from |
| `PIPELINE_PATH` | `models/preprocessing_pipeline.pkl` | Where the preprocessing pipeline is saved |

> Copy `.env.example` to `.env` and fill in values if starting fresh.

---

## Running Locally (Without Docker)

Run each command in a **separate terminal**.

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Start MongoDB

Make sure MongoDB is running on port 27017. If you have it installed:

```bash
# macOS/Linux
mongod --dbpath /data/db

# Windows (if installed as a service, it may already be running)
net start MongoDB
```

### Step 3 — Start the Data API

```bash
uvicorn data_api.main:app --port 8001 --reload
```

API docs available at: http://localhost:8001/docs

### Step 4 — Generate transactions

Run once to populate MongoDB with synthetic data (15,000 transactions):

```bash
python generate_data.py
```

Or specify a count:

```bash
python generate_data.py --count 10000
```

### Step 5 — Train the ML models

Run once after data generation. Trains all four models and saves the best one:

```bash
python -m ml_pipeline.train
```

This saves `models/best_model.pkl` and `models/preprocessing_pipeline.pkl`, and writes metrics to MongoDB.

### Step 6 — Start the ML API

```bash
uvicorn ml_api.main:app --port 8002 --reload
```

API docs available at: http://localhost:8002/docs

### Step 7 — Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Opens at: http://localhost:8501

### Step 8 — (Optional) Start MLflow UI

```bash
mlflow ui --port 5000
```

Opens at: http://localhost:5000

---

## Running with Docker Compose (single command)

Everything — MongoDB, data generation, model training, both APIs, and the dashboard — starts automatically in the correct order with one command.

### Step 1 — Build and start everything

```bash
docker-compose up --build
```

**What happens automatically:**
1. MongoDB starts and waits until healthy
2. Data API starts and waits until healthy
3. **Bootstrapper** runs — generates 15,000 transactions, then trains all 4 ML models
4. ML API starts after the bootstrapper finishes (model files are ready)
5. Dashboard starts last

The bootstrapper takes **3–8 minutes** the first time (training). Watch the logs — you'll see "Bootstrap complete" when it's done and the other services come up.

> **Restart-safe:** If you stop and restart with `docker-compose up`, the bootstrapper skips generation and training if data and model files already exist.

### Step 2 — Open the services

Once you see the dashboard container start, everything is ready:

| Service | URL |
|---|---|
| **Dashboard** | http://localhost:8501 |
| Data API docs | http://localhost:8001/docs |
| ML API docs | http://localhost:8002/docs |
| MLflow UI | http://localhost:5000 |

### Run in background (detached)

```bash
docker-compose up --build -d
```

Then watch bootstrapper progress with:

```bash
docker logs -f banking_bootstrapper
```

### Stopping everything

```bash
docker-compose down
```

To also wipe stored data (MongoDB, MLflow, model files) and start completely fresh:

```bash
docker-compose down -v
```

---

## API Endpoints

### Data API (port 8001)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/api/transactions/generate` | Add a single transaction |
| `POST` | `/api/transactions/generate/bulk?count=N` | Bulk generate N transactions (max 20,000) |
| `GET` | `/api/transactions` | List transactions (paginated) |
| `GET` | `/api/transactions/{id}` | Get a single transaction by ID |

### ML API (port 8002)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/api/ml/predict` | Predict risk for a transaction |
| `GET` | `/api/ml/predictions` | Prediction history |
| `GET` | `/api/ml/metrics` | Model performance metrics |

---

## ML Models Trained

| Model | Library |
|---|---|
| Logistic Regression | scikit-learn |
| Decision Tree | scikit-learn |
| Random Forest | scikit-learn |
| XGBoost | xgboost |

Best model is selected by **macro F1-score** and saved to `models/`. The ML API loads it once at startup — no retraining on requests.

---

## Risk Categories

| Class | Label | Description |
|---|---|---|
| 0 | Normal | Regular transaction with no risk indicators |
| 1 | Suspicious | Minor anomalies detected |
| 2 | High Risk | Multiple risk factors present |
| 3 | Fraudulent | Strong fraud indicators |

---

## Project Structure

```
ml-case-study/
├── data_api/           # FastAPI — transaction generation & storage
├── ml_api/             # FastAPI — ML prediction service
├── ml_pipeline/        # Training pipeline (data loading, EDA, training)
├── dashboard/          # Streamlit frontend
├── models/             # Saved model artifacts (created after training)
├── generate_data.py    # Convenience script for bulk data generation
├── requirements.txt
├── docker-compose.yml
├── .env                # Local environment config
└── .env.example        # Template (no real credentials)
```

---

> **Disclaimer:** This is an educational simulation. Predictions must not be used independently to block real financial transactions.
