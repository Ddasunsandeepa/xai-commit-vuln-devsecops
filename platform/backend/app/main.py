import logging
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.exceptions import HTTPException
from app.core.config import get_settings
from app.api import system, tenants, model_registry

def create_app():
    settings = get_settings()
    logging.basicConfig(level=settings.logging_level)
    application = FastAPI(swagger_ui_init_oauth={"clientId": settings.oidc_client_id, "usePkceWithAuthorizationCodeGrant": True, "scopes": "openid profile email"}, title=settings.app_name, version=settings.version, description="Research-grade vulnerability intelligence platform; inference is not integrated.")
    application.add_middleware(CORSMiddleware, allow_origins=settings.cors_allowlist, allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])
    @application.get("/")
    def root():
        return {"name": settings.app_name, "version": settings.version, "environment": settings.environment, "status": "running"}
    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc):
        return JSONResponse({"error": {"code": "http_error", "message": exc.detail}}, status_code=exc.status_code, headers=exc.headers)
    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc):
        # Do not echo submitted values, URLs, tokens or Pydantic context.
        return JSONResponse({"error": {"code": "validation_error", "message": "Invalid request", "fields": [".".join(map(str, e["loc"])) for e in exc.errors()]}}, status_code=422)
    @application.exception_handler(IntegrityError)
    async def integrity_error(request: Request, exc):
        return JSONResponse({"error": {"code": "constraint_violation", "message": "Resource conflicts with an existing record or relationship"}}, status_code=409)
    @application.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc):
        return JSONResponse({"error": {"code": "database_unavailable", "message": "Database operation unavailable"}}, status_code=503)
    application.include_router(system.router, prefix=settings.api_prefix, tags=["system"])
    application.include_router(tenants.router, prefix=settings.api_prefix, tags=["organizations"])
    application.include_router(model_registry.router, prefix=settings.api_prefix)
    return application

app = create_app()
