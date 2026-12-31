import uuid
from datetime import datetime, timezone, timedelta
from unittest.mock import Mock
import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text, select, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from app.main import app
from app.core.auth import Principal, get_principal, current_user
from app.core.config import Settings
from app.core.database import get_db, get_engine, set_context
from app.models.domain import Repository, ScanJob

@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()

def identify(subject):
    principal = Principal("https://synthetic.invalid", subject, subject + "@example.invalid", subject)
    app.dependency_overrides[get_principal] = lambda: principal
    return principal

def organization(client, prefix="org"):
    response = client.post("/api/v1/organizations", json={"name": prefix, "slug": prefix + "-" + uuid.uuid4().hex})
    assert response.status_code == 201, response.text
    return response.json()["id"]

def repository(client, org):
    response = client.post(f"/api/v1/organizations/{org}/repositories", json={"name": "synthetic", "provider": "github", "external_id": uuid.uuid4().hex, "url": "https://example.invalid/repo"})
    assert response.status_code == 201, response.text
    return response.json()["id"]

def test_health_capabilities_openapi(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").json()["status"] == "healthy"
    assert client.get("/api/v1/capabilities").json()["model_inference"] == "unavailable"
    assert "/api/v1/organizations" in client.get("/openapi.json").json()["paths"]

def test_unauthenticated(client):
    assert client.get("/api/v1/organizations").status_code == 401
    assert client.get("/api/v1/organizations", headers={"Authorization": "Bearer invalid"}).status_code in (401,503)

def test_configuration_fails_closed():
    assert not Settings(database_url="postgresql+psycopg://a:b@localhost/db",
                        redis_url="redis://localhost", _env_file=None).fixture_simulation_enabled
    with pytest.raises(ValueError, match="Fixture simulation"):
        Settings(environment="production", fixture_simulation_enabled=True,
                 database_url="postgresql+psycopg://a:b@localhost/db", redis_url="redis://localhost")
    with pytest.raises(ValueError):
        Settings(environment="production", database_url="postgresql+psycopg://a:b@localhost/db", redis_url="redis://localhost")
    with pytest.raises(ValueError):
        Settings(database_url="postgresql+psycopg://a:b@localhost/db", redis_url="redis://localhost", auth_algorithms=["none"])

@pytest.mark.integration
def test_database_migration_and_runtime_role():
    with get_engine().connect() as db:
        assert db.scalar(text("SELECT version_num FROM alembic_version")) == "0004"
        assert db.execute(text("SELECT rolsuper,rolbypassrls FROM pg_roles WHERE rolname=current_user")).one() == (False, False)
        assert db.scalar(text("SELECT count(*) FROM pg_tables WHERE schemaname='public' AND tableowner=current_user")) == 0
        assert db.scalar(text("SELECT count(*) FROM pg_class WHERE relname IN ('organizations','organization_memberships','repositories','scan_jobs','scan_bindings','findings','audit_events','users') AND relrowsecurity")) == 8

@pytest.mark.integration
def test_organization_repository_scan_lifecycle(client):
    identify("owner-" + uuid.uuid4().hex)
    org = organization(client)
    assert client.get(f"/api/v1/organizations/{org}").status_code == 200
    repo = repository(client, org)
    assert len(client.get(f"/api/v1/organizations/{org}/repositories").json()) == 1
    payload = {"repository_id": repo, "commit_sha": "a"*40}
    response = client.post(f"/api/v1/organizations/{org}/scan-jobs", json=payload)
    assert response.status_code == 201, response.text
    scan = response.json()
    assert scan["status"] == "pending" and scan["completed_at"] is None
    assert client.post(f"/api/v1/organizations/{org}/scan-jobs/{scan['id']}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/v1/organizations/{org}/scan-jobs/{scan['id']}/cancel").status_code == 409
    assert client.post(f"/api/v1/organizations/{org}/repositories/{repo}/archive").status_code == 200
    assert client.post(f"/api/v1/organizations/{org}/scan-jobs", json=payload).status_code == 409

@pytest.mark.integration
def test_membership_roles_duplicates_and_cross_tenant(client):
    viewer = identify("viewer-" + uuid.uuid4().hex)
    viewer_id = client.get("/api/v1/me").json()["id"]
    owner = identify("owner-" + uuid.uuid4().hex)
    org = organization(client)
    repo = repository(client, org)
    body = {"user_id": viewer_id, "role": "viewer"}
    assert client.post(f"/api/v1/organizations/{org}/memberships", json=body).status_code == 201
    assert client.post(f"/api/v1/organizations/{org}/memberships", json=body).status_code == 409
    app.dependency_overrides[get_principal] = lambda: viewer
    assert client.get(f"/api/v1/organizations/{org}/repositories").status_code == 200
    assert client.post(f"/api/v1/organizations/{org}/scan-jobs", json={"repository_id": repo, "commit_sha": "a"*40}).status_code == 403
    identify("outsider-" + uuid.uuid4().hex)
    other = organization(client)
    assert client.get(f"/api/v1/organizations/{org}/repositories/{repo}").status_code == 403
    assert client.get(f"/api/v1/organizations/{other}/repositories/{repo}").status_code == 404
    assert client.post(f"/api/v1/organizations/{other}/scan-jobs", json={"repository_id": repo,"commit_sha":"a"*40}).status_code == 404

@pytest.mark.integration
def test_rls_cross_tenant_foreign_key_and_pool_reset(client):
    principal = identify("isolation-" + uuid.uuid4().hex)
    org1 = organization(client); repo1 = repository(client,org1)
    org2 = organization(client); repo2 = repository(client,org2)
    engine = create_engine(get_engine().url, pool_size=1, max_overflow=0)
    with Session(engine) as db, db.begin():
        set_context(db,principal,org1)
        assert db.scalar(select(Repository).where(Repository.id==uuid.UUID(repo2))) is None
        assert db.scalar(select(Repository).where(Repository.id==uuid.UUID(repo1))) is not None
    with engine.connect() as db:
        assert db.scalar(text("SELECT NULLIF(current_setting('app.tenant_id',true),'')")) is None
        assert db.scalar(text("SELECT count(*) FROM repositories")) == 0
    with pytest.raises(IntegrityError):
        with Session(engine) as db, db.begin():
            set_context(db,principal,org1)
            db.add(ScanJob(organization_id=uuid.UUID(org1),repository_id=uuid.UUID(repo2),commit_sha="b"*40))
            db.flush()
    engine.dispose()

@pytest.mark.integration
def test_readiness_healthy(client):
    assert client.get("/api/v1/ready").status_code == 200

def test_readiness_failure(client,monkeypatch):
    import app.api.system as system
    monkeypatch.setattr(system,"get_engine",Mock(side_effect=ConnectionError("private connection details")))
    monkeypatch.setattr(system,"get_redis",Mock(side_effect=ConnectionError("private redis details")))
    response=client.get("/api/v1/ready")
    assert response.status_code == 503
    assert "private" not in response.text

def test_invalid_request_redaction(client):
    identify("validation")
    db = Mock(spec=Session)
    app.dependency_overrides[get_db] = lambda: db
    response=client.post("/api/v1/organizations",json={"name":"x","slug":"INVALID","secret":"do-not-echo"})
    assert response.status_code==422
    assert "do-not-echo" not in response.text
    assert not db.mock_calls

def test_jwt_signature_issuer_audience_expiration(client,monkeypatch):
    from cryptography.hazmat.primitives.asymmetric import rsa
    import app.core.auth as auth
    from app.core.config import get_settings
    key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    settings=get_settings().model_copy(update={"oidc_issuer":"https://issuer.invalid","oidc_audience":"api","oidc_jwks_url":"https://issuer.invalid/keys"})
    monkeypatch.setattr(auth,"get_settings",lambda:settings)
    monkeypatch.setattr(auth,"jwks_client",lambda url:Mock(get_signing_key_from_jwt=lambda token:Mock(key=key.public_key())))
    claims={"typ":"Bearer","iss":"https://issuer.invalid","aud":"api","sub":"test","iat":datetime.now(timezone.utc),"exp":datetime.now(timezone.utc)+timedelta(minutes=5)}
    credentials=lambda token:auth.HTTPAuthorizationCredentials(scheme="Bearer",credentials=token)
    assert auth.get_principal(credentials(jwt.encode(claims,key,algorithm="RS256"))).subject=="test"
    for change in ({"iss":"https://evil.invalid"},{"aud":"wrong"},{"exp":datetime.now(timezone.utc)-timedelta(seconds=5)}):
        with pytest.raises(auth.HTTPException) as error:
            auth.get_principal(credentials(jwt.encode(claims|change,key,algorithm="RS256")))
        assert error.value.status_code==401
    other=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    with pytest.raises(auth.HTTPException):
        auth.get_principal(credentials(jwt.encode(claims,other,algorithm="RS256")))
    with pytest.raises(auth.HTTPException):
        auth.get_principal(credentials(jwt.encode(claims,key=None,algorithm="none")))

@pytest.mark.integration
def test_nonmember_cannot_forge_tenant_context(client):
    identify("rls-owner-"+uuid.uuid4().hex)
    org=organization(client); repo=repository(client,org)
    outsider=identify("rls-outsider-"+uuid.uuid4().hex)
    with Session(get_engine()) as db, db.begin():
        current_user(db,outsider)
        set_context(db,outsider,org)
        assert db.scalar(text("SELECT count(*) FROM repositories WHERE id=:id"),{"id":repo})==0
    from sqlalchemy.exc import DBAPIError
    with pytest.raises(DBAPIError):
        with Session(get_engine()) as db, db.begin():
            set_context(db,outsider,org)
            db.add(Repository(organization_id=uuid.UUID(org),name="forged",provider="github",external_id=uuid.uuid4().hex,url="https://example.invalid/forged"))
            db.flush()

@pytest.mark.integration
def test_context_reset_after_rollback(client):
    principal=identify("rollback-"+uuid.uuid4().hex)
    org=organization(client)
    engine=create_engine(get_engine().url,pool_size=1,max_overflow=0)
    with pytest.raises(RuntimeError):
        with Session(engine) as db, db.begin():
            set_context(db,principal,org)
            raise RuntimeError("synthetic rollback")
    with engine.connect() as db:
        assert db.scalar(text("SELECT NULLIF(current_setting('app.tenant_id',true),'')")) is None
        assert db.scalar(text("SELECT NULLIF(current_setting('app.subject',true),'')")) is None
    engine.dispose()

@pytest.mark.integration
def test_admin_cannot_promote_members(client):
    admin=identify("admin-"+uuid.uuid4().hex)
    admin_id=client.get("/api/v1/me").json()["id"]
    identify("admin-owner-"+uuid.uuid4().hex)
    org=organization(client)
    assert client.post(f"/api/v1/organizations/{org}/memberships",json={"user_id":admin_id,"role":"admin"}).status_code==201
    app.dependency_overrides[get_principal]=lambda:admin
    assert client.post(f"/api/v1/organizations/{org}/memberships",json={"user_id":admin_id,"role":"admin"}).status_code==403
    assert client.post(f"/api/v1/organizations/{org}/memberships",json={"user_id":admin_id,"role":"owner"}).status_code==422

@pytest.mark.integration
def test_secret_repository_url_rejected_and_audit_safe(client):
    principal=identify("audit-"+uuid.uuid4().hex)
    org=organization(client)
    response=client.post(f"/api/v1/organizations/{org}/repositories",json={"name":"x","provider":"github","external_id":"x","url":"https://token:secret@example.invalid/repo"})
    assert response.status_code==422 and "token:secret" not in response.text
    with Session(get_engine()) as db, db.begin():
        set_context(db,principal,org)
        rows=db.execute(text("SELECT sanitized_metadata FROM audit_events WHERE organization_id=:org"),{"org":org}).all()
        assert rows and all(row[0]=={} for row in rows)
