from fastapi import FastAPI
from contextlib import asynccontextmanager
from .database import get_db, close_client
from .predictor import load_artifacts
from .routes import router
import logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = get_db()
    await db.predictions.create_index("transaction_id")
    try:
        load_artifacts()
        logger.info("Model artifacts loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(str(e))
    yield
    await close_client()


app = FastAPI(title="ML Prediction API", version="1.0.0", lifespan=lifespan)
app.include_router(router)
