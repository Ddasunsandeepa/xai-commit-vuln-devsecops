from functools import lru_cache
from typing import Literal
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VULNINTEL_", env_file=".env", extra="ignore")
    app_name: str = "VulnIntel AI"
    version: str = "0.2.0"
    environment: Literal["development", "test", "production"] = "development"
    database_url: SecretStr
    redis_url: SecretStr
    api_prefix: str = "/api/v1"
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    cors_allowlist: list[str] = []
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    auth_algorithms: list[str] = ["RS256"]

    @model_validator(mode="after")
    def validate_config(self):
        if not self.database_url.get_secret_value().startswith("postgresql+psycopg://"):
            raise ValueError("A PostgreSQL psycopg connection is required")
        if not self.redis_url.get_secret_value().startswith(("redis://", "rediss://")):
            raise ValueError("A Redis connection is required")
        if not self.api_prefix.startswith("/") or self.api_prefix.endswith("/"):
            raise ValueError("Invalid API prefix")
        if not self.auth_algorithms or set(self.auth_algorithms) - {"RS256", "RS384", "RS512", "ES256"}:
            raise ValueError("Only approved asymmetric JWT algorithms are supported")
        configured = [self.oidc_issuer, self.oidc_audience, self.oidc_jwks_url]
        if any(configured) and not all(configured):
            raise ValueError("Configure issuer, audience and trusted JWKS URL together")
        if all(configured) and (not self.oidc_issuer.startswith("https://") or not self.oidc_jwks_url.startswith("https://")):
            raise ValueError("OIDC issuer and JWKS must use HTTPS")
        if "*" in self.cors_allowlist:
            raise ValueError("Explicit CORS origins are required")
        if self.environment == "production" and (not all(configured) or not self.redis_url.get_secret_value().startswith("rediss://") or "sslmode=verify-full" not in self.database_url.get_secret_value()):
            raise ValueError("Production requires OIDC and verified encrypted infrastructure connections")
        return self

@lru_cache
def get_settings():
    return Settings()
