from fastapi import FastAPI
from contextlib import asynccontextmanager
from .database import get_client, close_client
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure indexes on startup
    from .database import get_db
    db = get_db()
    await db.transactions.create_index("transaction_id", unique=True)
    await db.transactions.create_index("customer_id")
    yield
    await close_client()


app = FastAPI(title="Transaction Data Generation API", version="1.0.0", lifespan=lifespan)
app.include_router(router)
