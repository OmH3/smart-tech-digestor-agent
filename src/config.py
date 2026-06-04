from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    tavily_api_key: str
    ollama_base_url: str = "https://ollama.com/"
    llm_model: str = "ministral-3:8b"
    llm_temperature: float = 0.3
    max_search_results: int = 8
    digest_max_articles: int = 5
