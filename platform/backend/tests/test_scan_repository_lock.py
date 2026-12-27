"""Exercise the actual restricted PostgreSQL role and independent transactions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
from time import monotonic, sleep
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from app.api.tenants import archive_repository, create_scan
from app.core.auth import get_principal
from app.core.database import get_engine, set_context
from app.intelligence.commit_binding import ROOT_SHA, resolve_input
from app.intelligence.registry import get_registry
from app.main import app
from app.models.domain import Repository, User
from app.schemas.api import ScanCreate
from test_commit_binding import REPOSITORY, REQUEST
from test_foundation import client, identify, organization

pytestmark = pytest.mark.integration
LOCK = text("SELECT public.app_lock_scan_repository(:org, :repo)")


def actor(client, role):
    principal = identify(f"{role}-{uuid4().hex}")
    return principal, UUID(client.get("/api/v1/me").json()["id"])


@pytest.fixture
def workspace(client):
    owner = actor(client, "owner")
    org = UUID(organization(client))
    base = f"/api/v1/organizations/{org}"
    repo = UUID(client.post(base + "/repositories", json=REPOSITORY).json()["id"])
    return org, repo, owner


def member(client, workspace, role):
    org, _, owner = workspace
    if role == "owner":
        return owner
    principal, uid = actor(client, role)
    app.dependency_overrides[get_principal] = lambda: owner[0]
    response = client.post(f"/api/v1/organizations/{org}/memberships",
                           json={"role": role, "user_id": str(uid)})
    assert response.status_code == 201
    app.dependency_overrides[get_principal] = lambda: principal
    return principal, uid


@contextmanager
def transaction(principal, org):
    with Session(get_engine()) as session, session.begin():
        set_context(session, principal, org)
        session.execute(text("SET LOCAL lock_timeout = '8s'"))
        session.execute(text("SET LOCAL statement_timeout = '12s'"))
        yield session


def counts(db, org):
    return tuple(db.scalar(text(f"SELECT count(*) FROM public.{name} WHERE organization_id=:org"),
                           {"org": org}) for name in ("scan_jobs", "scan_bindings", "audit_events"))


@pytest.mark.parametrize("role", ["owner", "admin", "analyst", "developer"])
def test_scan_roles(client, workspace, role):
    org, repo, owner = workspace
    principal, uid = member(client, workspace, role)
    base = f"/api/v1/organizations/{org}"
    path = base + "/scan-jobs"
    request = {**REQUEST, "repository_id": str(repo)}
    with transaction(owner[0], org) as db:
        before = counts(db, org)
    for change, status in [
        ({"commit_sha": ROOT_SHA}, 422),
        ({"model": {**REQUEST["model"], "candidate": "unknown"}}, 404),
        ({"model": {**REQUEST["model"], "version": "unknown"}}, 409),
        ({"model": {**REQUEST["model"], "mode": "combined"}}, 422),
    ]:
        assert client.post(path, json={**request, **change}).status_code == status
    with transaction(owner[0], org) as db:
        assert counts(db, org) == before
    if role in ("analyst", "developer"):
        assert client.post(base + f"/repositories/{repo}/archive").status_code == 403
        with transaction(principal, org) as db:
            result = db.execute(text("UPDATE repositories SET status='archived' WHERE id=:repo"),
                                {"repo": repo})
            assert result.rowcount == 0
    bound = client.post(path, json=request)
    legacy = client.post(path, json={**request, "model": None})
    assert bound.status_code == legacy.status_code == 201
    job, old = bound.json(), legacy.json()
    assert job["status"] == old["status"] == "pending"
    assert old["binding"] is None
    assert job["organization_id"] == str(org) and job["repository_id"] == str(repo)
    with transaction(principal, org) as db:
        expected = resolve_input(db.get(Repository, repo), request["commit_sha"],
                                 ScanCreate(**request).model).digest()
        assert job["binding"]["input_sha256"] == expected
        assert job["binding"]["inference_readiness"] == "disabled"
        assert db.execute(text("""
            SELECT requester_id, provenance->'summary'->>'input_sha256'
            FROM scan_bindings WHERE organization_id=:org AND scan_job_id=:job
        """), {"org": org, "job": job["id"]}).all() == [(uid, expected)]
        assert counts(db, org) == (before[0] + 2, before[1] + 1, before[2] + 2)
        for item, action in [(job, "scan.bound"), (old, "scan.created")]:
            assert db.execute(text("""
                SELECT actor_id, action FROM audit_events WHERE organization_id=:org AND resource_id=:job
            """), {"org": org, "job": item["id"]}).all() == [(uid, action)]
    app.dependency_overrides[get_principal] = lambda: owner[0]
    assert client.post(base + f"/repositories/{repo}/archive").status_code == 200
    app.dependency_overrides[get_principal] = lambda: principal
    for model in (request["model"], None):
        assert client.post(path, json={**request, "model": model}).status_code == 409
    with transaction(owner[0], org) as db:
        assert counts(db, org) == (before[0] + 2, before[1] + 1, before[2] + 3)


def test_unauthorized_contexts(client, workspace):
    org, repo, owner = workspace
    path = f"/api/v1/organizations/{org}/scan-jobs"
    body = {**REQUEST, "repository_id": str(repo)}
    viewer, _ = member(client, workspace, "viewer")
    outsider, _ = actor(client, "outsider")
    other = UUID(organization(client))
    params = {"org": org, "repo": repo}
    with transaction(owner[0], org) as db:
        before = counts(db, org)
        assert db.scalar(LOCK, {**params, "repo": uuid4()}) is False
        assert db.scalar(LOCK, {**params, "org": other}) is False
    for principal, context in [(owner[0], None), (owner[0], other), (viewer, org), (outsider, org)]:
        with transaction(principal, context) as db:
            assert db.scalar(LOCK, params) is False
    with Session(get_engine()) as db, db.begin():
        assert db.scalar(LOCK, params) is False
    assert client.post(path, json=body).status_code == 403
    assert client.post(f"/api/v1/organizations/{other}/scan-jobs", json=body).status_code == 404
    app.dependency_overrides[get_principal] = lambda: viewer
    assert client.post(path, json=body).status_code == 403
    app.dependency_overrides.pop(get_principal)
    assert client.post(path, json=body).status_code == 401
    with transaction(owner[0], org) as db:
        assert counts(db, org) == before


def test_function_acl_and_immutable_bindings(client, workspace):
    org, _, owner = workspace
    with transaction(owner[0], org) as db:
        function = db.execute(text("""
            SELECT p.prosecdef, p.proconfig, p.proowner <> c.relowner, p.proowner <> current_role::regrole,
                   has_function_privilege(current_user, p.oid, 'EXECUTE'),
                   EXISTS (SELECT 1 FROM aclexplode(p.proacl) a WHERE a.grantee=0),
                   (SELECT count(*) FROM aclexplode(p.proacl)),
                   r.rolname, r.rolcanlogin, r.rolsuper, r.rolbypassrls, r.rolcreaterole, r.rolcreatedb,
                   pg_has_role(current_user, r.oid, 'MEMBER')
            FROM pg_proc p JOIN pg_class c ON c.oid='public.repositories'::regclass
            JOIN pg_roles r ON r.oid=p.proowner
            WHERE p.oid='public.app_lock_scan_repository(uuid,uuid)'::regprocedure
        """)).one()
        assert function == (True, ["search_path=pg_catalog, pg_temp"], True, True, True, False, 2,
                            "vulnintel_scan_locker", False, False, False, False, False, False)
        assert not db.scalar(text("SELECT has_table_privilege('vulnintel_scan_locker', 'repositories', 'UPDATE')"))
        assert not db.scalar(text("SELECT has_column_privilege('vulnintel_scan_locker', 'repositories', 'status', 'UPDATE')"))
        for privilege in ("UPDATE", "DELETE", "TRUNCATE"):
            assert not db.scalar(text("SELECT has_table_privilege(current_user, 'scan_bindings', :p)"),
                                 {"p": privilege})
    for sql in ("UPDATE scan_bindings SET provenance=provenance WHERE false",
                "DELETE FROM scan_bindings WHERE false", "TRUNCATE scan_bindings"):
        with pytest.raises(ProgrammingError) as denied:
            with transaction(owner[0], org) as db:
                db.execute(text(sql))
        assert denied.value.orig.sqlstate == "42501"


def wait_for_blocker(db, waiting, holding):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        if db.scalar(text("SELECT :holding = ANY(pg_blocking_pids(:waiting))"),
                     {"holding": holding, "waiting": waiting}):
            return
        sleep(0.02)
    pytest.fail("Expected PostgreSQL to report the competing transaction as blocked")


@pytest.mark.parametrize("order", ["scan_first", "archive_first", "rollback"])
def test_archive_serialization(client, workspace, order):
    org, repo, owner = workspace
    developer = member(client, workspace, "developer")
    request = ScanCreate(**{**REQUEST, "repository_id": str(repo)})
    started = Queue()

    def submit(db):
        return create_scan(org, request, db.get(User, developer[1]), db, get_registry())

    def archive(db):
        return archive_repository(org, repo, db.get(User, owner[1]), db)

    def contender():
        principal = developer if order == "archive_first" else owner
        with transaction(principal[0], org) as db:
            if order == "archive_first":
                # Exercise the identity map even when a previously loaded row is stale.
                cached = db.get(Repository, repo)
                assert cached.status == "active"
            started.put(db.scalar(text("SELECT pg_backend_pid()")))
            if order == "archive_first":
                try:
                    submit(db)
                except HTTPException as exc:
                    return exc.status_code
                pytest.fail("Scan accepted after archival")
            return archive(db).status

    with ThreadPoolExecutor(max_workers=1) as pool:
        principal = owner if order == "archive_first" else developer
        with transaction(principal[0], org) as db:
            before = counts(db, org)
            holding = db.scalar(text("SELECT pg_backend_pid()"))
            if order == "archive_first":
                archive(db)
            else:
                submit(db)
                db.flush()
            future = pool.submit(contender)
            waiting = started.get(timeout=4)
            assert holding != waiting
            wait_for_blocker(db, waiting, holding)
            assert not future.done()
            if order == "rollback":
                db.rollback()
        assert future.result(timeout=10) == (409 if order == "archive_first" else "archived")
    with transaction(owner[0], org) as db:
        assert db.get(Repository, repo).status == "archived"
        created = int(order == "scan_first")
        assert counts(db, org) == (before[0] + created, before[1] + created, before[2] + 1 + created)
        if created:
            actions = db.scalars(text("""
                SELECT action FROM audit_events WHERE organization_id=:org
                  AND action IN ('scan.bound','repository.archived') ORDER BY created_at
            """), {"org": org}).all()
            assert actions == ["scan.bound", "repository.archived"]
