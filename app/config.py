"""Central configuration, loaded from environment / .env via pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Secrets 
    openai_api_key: str = ""
    pinecone_api_key: str = ""

    # Models 
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536  # text-embedding-3-small native dimension
    chat_model: str = "gpt-4o"

    # Pinecone 
    pinecone_index_name: str = "health-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = "hfpef-kb"

    # Retrieval
    top_k: int = 5
    similarity_threshold: float = 0.50
    min_evidence_chunks: int = 1

    # Chunking 
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Guardrail
    enable_llm_guardrail: bool = True

    # Paths 
    data_dir: str = "data"
    db_path: str = "logs/research_log.db"


settings = Settings()
