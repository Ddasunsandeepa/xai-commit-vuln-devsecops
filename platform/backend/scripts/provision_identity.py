"""Local-only, repeatable dedicated identity database provisioning. No volume reset."""
import secrets
from pathlib import Path
from dotenv import dotenv_values
import psycopg
from psycopg import sql
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[2]
def prepare():
    infra = ROOT / "infrastructure/docker/.env"
    values = dict(dotenv_values(infra))
    additions = {"KEYCLOAK_DB_PASSWORD": secrets.token_hex(24), "KEYCLOAK_ADMIN_USERNAME": "local-admin", "KEYCLOAK_ADMIN_PASSWORD": secrets.token_hex(24), "DEV_ALICE_PASSWORD": secrets.token_urlsafe(24), "DEV_BOB_PASSWORD": secrets.token_urlsafe(24)}
    with infra.open("a", encoding="utf-8") as stream:
        for key, value in additions.items():
            if not values.get(key):
                stream.write(f"\n{key}={value}\n"); values[key] = value
    backend = ROOT / "backend/.env"
    config = dotenv_values(backend)
    url = make_url(config["VULNINTEL_MIGRATION_DATABASE_URL"])
    with psycopg.connect(host=url.host, port=url.port, dbname=url.database, user=url.username, password=url.password, autocommit=True) as db:
        if not db.execute("SELECT 1 FROM pg_roles WHERE rolname='vulnintel_identity'").fetchone():
            db.execute(sql.SQL("CREATE ROLE vulnintel_identity LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS PASSWORD {}").format(sql.Literal(values["KEYCLOAK_DB_PASSWORD"])))
        flags = db.execute("SELECT rolsuper, rolcreaterole, rolcreatedb, rolbypassrls FROM pg_roles WHERE rolname='vulnintel_identity'").fetchone()
        if any(flags):
            raise RuntimeError("Existing identity role is unexpectedly privileged")
        if not db.execute("SELECT 1 FROM pg_database WHERE datname='vulnintel_identity'").fetchone():
            db.execute("CREATE DATABASE vulnintel_identity OWNER vulnintel_identity")
        owner = db.execute("SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname='vulnintel_identity'").fetchone()[0]
        if owner != "vulnintel_identity":
            raise RuntimeError("Existing identity database has an unexpected owner")
        db.execute("REVOKE CONNECT ON DATABASE vulnintel_identity FROM PUBLIC")
        db.execute("GRANT CONNECT ON DATABASE vulnintel_identity TO vulnintel_identity")
    updates = {"VULNINTEL_OIDC_ISSUER":"http://127.0.0.1:8180/realms/vulnintel", "VULNINTEL_OIDC_AUDIENCE":"vulnintel-api", "VULNINTEL_OIDC_JWKS_URL":"http://127.0.0.1:8180/realms/vulnintel/protocol/openid-connect/certs", "VULNINTEL_OIDC_ALLOW_LOOPBACK_HTTP":"true"}
    lines = backend.read_text().splitlines()
    for key,value in updates.items():
        if key not in config:
            lines.append(f"{key}={value}")
        elif config[key] != value:
            raise RuntimeError("Existing OIDC settings differ; review manually before changing")
    backend.write_text("\n".join(lines)+"\n")
    print("Dedicated identity database provisioned; ignored local configuration prepared. Secrets omitted.")
if __name__ == "__main__":
    prepare()
