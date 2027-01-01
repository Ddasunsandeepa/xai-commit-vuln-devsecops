from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VULNINTEL_", env_file=".env", extra="ignore")
    app_name: str = "VulnIntel AI"
    version: str = "0.2.0"
    environment: Literal["development", "test", "production"] = "development"
    fixture_simulation_enabled: bool = False
    database_url: SecretStr
    redis_url: SecretStr
    api_prefix: str = "/api/v1"
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    cors_allowlist: list[str] = []
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_allow_loopback_http: bool = False
    oidc_client_id: str = "vulnintel-web"
    auth_algorithms: list[str] = ["RS256"]

    @model_validator(mode="after")
    def validate_config(self):
        if self.fixture_simulation_enabled and self.environment == "production":
            raise ValueError("Fixture simulation is restricted to development and test")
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
        if self.oidc_allow_loopback_http and self.environment == "production":
            raise ValueError("Loopback HTTP is forbidden in production")
        if all(configured):
            issuer, jwks = urlsplit(self.oidc_issuer), urlsplit(self.oidc_jwks_url)
            for url in (issuer, jwks):
                if not url.hostname or url.username or url.password or url.query or url.fragment:
                    raise ValueError("Invalid trusted OIDC URL")
                local_http = self.oidc_allow_loopback_http and self.environment in {"development", "test"} and url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}
                if url.scheme != "https" and not local_http:
                    raise ValueError("OIDC requires HTTPS or explicit development loopback HTTP")
            if (issuer.scheme, issuer.hostname, issuer.port) != (jwks.scheme, jwks.hostname, jwks.port):
                raise ValueError("Issuer and trusted JWKS must share an origin")
            if self.oidc_issuer.endswith("/") or jwks.path != issuer.path + "/protocol/openid-connect/certs":
                raise ValueError("Use the exact Keycloak realm issuer and certificate endpoint")
        if "*" in self.cors_allowlist:
            raise ValueError("Explicit CORS origins are required")
        if self.environment == "production" and (not all(configured) or not self.redis_url.get_secret_value().startswith("rediss://") or "sslmode=verify-full" not in self.database_url.get_secret_value()):
            raise ValueError("Production requires OIDC and verified encrypted infrastructure connections")
        return self

@lru_cache
def get_settings():
    return Settings()
