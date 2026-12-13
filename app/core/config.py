from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "FastAPI Project"
    database_url: str = (
        "postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb"
    )
    redis_url: str = "redis://localhost:6379/0"
    debug: bool = True
    embedding_dim: int = 384  # all-MiniLM-L6-v2 embedding dimension
    chunk_size: int = 500
    overlap: int = 100

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )
    project_description: str = "A FastAPI project for evaluating RAG systems."


settings = Settings()
