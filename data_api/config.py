from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "banking_db"
    mlflow_tracking_uri: str = "http://localhost:5000"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
