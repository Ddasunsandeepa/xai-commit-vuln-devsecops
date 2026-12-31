"""PostgreSQL-only contract tests. Worker logins exist only on a disposable cluster."""
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from queue import Queue
from secrets import token_hex
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ProgrammingError

from app.api.tenants import create_scan
from app.core.auth import get_principal
from app.core.config import get_settings
from app.core.database import get_engine
from app.intelligence.registry import get_registry
from app.main import app
from app.models.domain import ScanExecutionEvent, User
from app.schemas.api import ScanCreate
from app.services.scan_queue import cancel_pending
from app.services.tenants import record_event
from app.workers.fixture_queue import FixtureQueue
from app.workers.contracts import FixtureClaim
from test_commit_binding import REPOSITORY, REQUEST
from test_foundation import organization
from test_scan_repository_lock import actor, client, member, transaction, wait_for_blocker, workspace

pytestmark = pytest.mark.integration
CLAIM = text("SELECT * FROM public.app_claim_fixture(:org, :seconds)")


@pytest.fixture(autouse=True)
def enable_fixture_admission(monkeypatch, admin):
    monkeypatch.setattr(get_settings(), "fixture_simulation_enabled", True)


@pytest.fixture(scope="module")
def admin():
    url = make_url(os.environ["VULNINTEL_QUEUE_TEST_ADMIN_URL"])
    runtime = get_engine().url
    assert os.environ["VULNINTEL_ENVIRONMENT"] == "test"
    assert url.host == runtime.host == "127.0.0.1" and url.port == runtime.port != 55432
    assert url.database == runtime.database == "postgres" and url.username == "postgres"
    engine = create_engine(url, hide_parameters=True)
    with engine.connect() as db:
        assert db.scalar(text("SELECT version_num FROM alembic_version")) == "0004"
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def workers(admin):
    queues = []
    with admin.begin() as db:
        for _ in range(2):
            name = "fixture_test_" + uuid4().hex
            password = token_hex(24)
            db.exec_driver_sql(f"CREATE ROLE {name} LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD '{password}'")
            db.exec_driver_sql(f"GRANT vulnintel_fixture_worker TO {name}")
            queues.append(FixtureQueue(create_engine(admin.url.set(username=name, password=password),
                                                     hide_parameters=True)))
    yield queues
    for queue in queues:
        queue.engine.dispose()
    with admin.begin() as db:
        for queue in queues:
            name = queue.engine.url.username
            db.execute(text("DELETE FROM fixture_worker_scopes WHERE worker_subject=:name"), {"name": name})
            db.exec_driver_sql(f"REVOKE vulnintel_fixture_worker FROM {name}")
            db.exec_driver_sql(f"DROP ROLE {name}")


@pytest.fixture
def queue_pair(admin, workspace, workers):
    with admin.begin() as db:
        for queue in workers:
            db.execute(text("INSERT INTO fixture_worker_scopes VALUES (:org, :name)"),
                       {"org": workspace[0], "name": queue.engine.url.username})
    return workers


def request(repo, key="fixture-request-001"):
    return {**REQUEST, "repository_id": str(repo),
            "execution": {"kind": "fixture_simulation", "idempotency_key": key}}


def endpoint(org):
    return f"/api/v1/organizations/{org}/scan-jobs"


def submit(client, org, body):
    result = client.post(endpoint(org), json=body)
    assert result.status_code == 201, result.text
    return result.json()


def stats(admin, org):
    with admin.connect() as db:
        return tuple(db.scalar(text(f"SELECT count(*) FROM public.{name} WHERE organization_id=:org"),
                               {"org": org}) for name in ("scan_jobs", "scan_bindings", "scan_executions",
                                                            "audit_events", "findings"))


def test_eligibility(client, workspace, queue_pair, admin):
    org, repo, owner = workspace
    queue = queue_pair[0]
    body = request(repo)
    for invalid in [
        {**body, "model": None},
        {**body, "trigger_type": "ci"},
        {**body, "execution": {**body["execution"], "kind": "scientific_inference"}},
        {**body, "execution": {**body["execution"], "idempotency_key": "short"}},
        {**body, "execution": {**body["execution"], "idempotency_key": "a" * 129}},
    ]:
        assert client.post(endpoint(org), json=invalid).status_code == 422
    member(client, workspace, "viewer")
    before = stats(admin, org)
    assert client.post(endpoint(org), json=body).status_code == 403
    actor(client, "outsider")
    assert client.post(endpoint(org), json=body).status_code == 403
    app.dependency_overrides.pop(get_principal)
    assert client.post(endpoint(org), json=body).status_code == 401
    assert stats(admin, org) == before
    app.dependency_overrides[get_principal] = lambda: owner[0]
    for model in (None, body["model"]):
        job = submit(client, org, {**REQUEST, "repository_id": str(repo), "model": model})
        assert job["execution"] is None
    assert queue.claim(org) is None
    opted = submit(client, org, body)
    assert opted["execution"]["kind"] == "fixture_simulation" and opted["execution"]["attempt"] == 0
    assert opted["binding"]["compatibility"] == "insufficient_evidence"
    assert opted["binding"]["inference_readiness"] == "disabled"
    assert body["execution"]["idempotency_key"] not in str(opted)
    assert "lease_id" not in str(opted) and "worker_subject" not in str(opted)
    claim = queue.claim(org)
    assert str(claim.job_id) == opted["id"] and claim.organization_id == org
    assert claim.kind == "fixture_simulation" and claim.attempt == 1
    assert claim.worker_subject == queue.engine.url.username and claim.lease_expires_at > datetime.now(timezone.utc)
    assert queue.complete(claim)
    assert queue.claim(org) is None
    assert stats(admin, org)[-1] == 0


def test_scoped_idempotency(client, workspace, admin):
    org, repo, owner = workspace
    body = request(repo)
    first = submit(client, org, body)
    assert submit(client, org, {**body, "commit_sha": body["commit_sha"].upper(),
                                "trigger_type": "manual"}) == first
    assert client.post(endpoint(org), json={**body, "commit_sha": "b" * 40}).status_code == 409
    assert submit(client, org, request(repo, "different-key-12345"))["id"] != first["id"]
    member(client, workspace, "developer")
    second = submit(client, org, body)
    assert second["id"] != first["id"]
    assert submit(client, org, body) == second
    other = UUID(organization(client))
    other_repo = client.post(f"/api/v1/organizations/{other}/repositories", json=REPOSITORY).json()["id"]
    assert submit(client, other, request(other_repo))["id"] not in (first["id"], second["id"])
    assert client.post(endpoint(other), json=body).status_code == 409
    assert stats(admin, org)[:3] == (3, 3, 3)
    assert stats(admin, other)[:3] == (1, 1, 1)
    app.dependency_overrides[get_principal] = lambda: owner[0]
    assert submit(client, org, body) == first


def test_concurrent_duplicate_and_rollback(client, workspace, admin):
    org, repo, owner = workspace
    before = stats(admin, org)
    payload = request(repo)
    barrier = Barrier(2, timeout=5)

    def create():
        with transaction(owner[0], org) as db:
            user = db.get(User, owner[1])
            barrier.wait()
            return create_scan(org, ScanCreate(**payload), user, db, get_registry()).id

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = [pool.submit(create) for _ in range(2)]
        assert ids[0].result(timeout=15) == ids[1].result(timeout=15)
    assert stats(admin, org) == tuple(a + b for a, b in zip(before, (1, 1, 1, 2, 0)))
    after = stats(admin, org)
    other = request(repo, "rollback-request-01")
    with pytest.raises(RuntimeError, match="rollback"):
        with transaction(owner[0], org) as db:
            create_scan(org, ScanCreate(**other), db.get(User, owner[1]), db, get_registry())
            db.flush()
            raise RuntimeError("rollback")
    assert stats(admin, org) == after
    assert submit(client, org, other)["status"] == "pending"


def test_worker_permissions(client, workspace, queue_pair, admin):
    org, repo, _ = workspace
    queue = queue_pair[0]
    other = UUID(organization(client))
    with pytest.raises(ProgrammingError) as denied:
        queue.claim(other)
    assert denied.value.orig.sqlstate == "42501"
    with pytest.raises(ProgrammingError) as denied:
        FixtureQueue(get_engine()).claim(org)
    assert denied.value.orig.sqlstate == "42501"
    with queue.engine.connect() as db:
        assert db.scalar(text("SELECT current_user=session_user"))
        assert not db.scalar(text("SELECT pg_has_role(current_user, 'vulnintel_queue_owner', 'MEMBER')"))
        assert not db.scalar(text("SELECT pg_has_role(current_user, 'vulnintel_runtime', 'MEMBER')"))
        for name in ("repositories", "findings", "scan_jobs", "scan_bindings", "scan_executions",
                     "audit_events", "fixture_worker_scopes"):
            for permission in ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE"):
                assert not db.scalar(text("SELECT has_table_privilege(current_user, :name, :perm)"),
                                     {"name": name, "perm": permission})
        assert not db.scalar(text("SELECT has_any_column_privilege(current_user,'scan_jobs','UPDATE')"))
    with admin.connect() as db:
        functions = db.execute(text("""
            SELECT p.prosecdef, p.proconfig, r.rolname, r.rolcanlogin, r.rolsuper, r.rolbypassrls,
                   EXISTS (SELECT 1 FROM aclexplode(p.proacl) WHERE grantee = 0)
            FROM pg_proc p JOIN pg_roles r ON r.oid = p.proowner
            WHERE p.proname IN ('app_claim_fixture','app_transition_fixture','app_recover_fixture')
        """)).all()
        assert functions == [(True, ["search_path=pg_catalog, pg_temp"], "vulnintel_queue_owner",
                              False, False, False, False)] * 3
    submit(client, org, request(repo))
    assert queue.claim(org)
    with pytest.raises(ProgrammingError):
        with queue.engine.begin() as db:
            db.execute(text("SELECT * FROM scan_bindings"))


def test_competing_claims_and_multiple_jobs(client, workspace, queue_pair):
    org, repo, _ = workspace
    a, b = queue_pair
    ids = [submit(client, org, request(repo, f"competing-job-{i:04}"))["id"] for i in range(3)]
    gate = Barrier(2, timeout=5)

    def compete(queue):
        gate.wait()
        return queue.claim(org)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(compete, q) for q in queue_pair]
        leases = [f.result(timeout=15) for f in results]
    assert all(leases) and len({lease.lease_id for lease in leases}) == 2
    with a.engine.begin() as db:
        row = db.execute(CLAIM, {"org": org, "seconds": 120}).one()
        assert b.claim(org) is None
        assert str(row.job_id) in ids
    assert {str(lease.job_id) for lease in leases} | {str(row.job_id)} == set(ids)
    assert a.claim(org) is None and b.claim(org) is None
    assert not b.complete(leases[0]) and not a.complete(leases[1])
    assert a.complete(leases[0]) and b.complete(leases[1])


def test_lease_renewal_retry_and_exhaustion(client, workspace, queue_pair, admin):
    org, repo, _ = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))
    first = a.claim(org, 30)
    extended = a.renew(first, 90)
    assert extended.lease_expires_at > first.lease_expires_at
    assert not b.complete(first) and not a.complete(first.model_copy(update={"lease_id": uuid4()}))
    assert a.retry(first, "timeout", 120)
    assert not a.complete(first) and a.renew(first) is None
    assert b.claim(org) is None
    path = endpoint(org) + "/" + job["id"]
    state = client.get(path).json()
    assert state["status"] == "pending" and state["execution"]["failure_reason"] == "timeout"
    with admin.begin() as db:
        db.execute(text("UPDATE scan_executions SET available_at=clock_timestamp() WHERE scan_job_id=:job"),
                   {"job": job["id"]})
    second = b.claim(org)
    assert second.attempt == 2 and second.lease_id != first.lease_id
    assert not a.fail(first, "timeout") and not b.complete(first)
    assert b.retry(second, "worker_error", 0)
    third = a.claim(org)
    assert third.attempt == 3 and not a.retry(third, "timeout", 0)
    assert not a.complete(first) and not a.expire_exhausted(third)
    assert a.fail(third, "worker_error")
    assert not a.complete(third) and not a.retry(third, "timeout", 0)
    assert b.claim(org) is None
    failed = client.get(path).json()
    assert failed["status"] == "failed" and failed["execution"]["failure_reason"] == "worker_error"
    assert failed["binding"] == job["binding"]
    assert client.post(path + "/cancel").status_code == 409


def test_expiry_fencing(client, workspace, queue_pair, admin):
    org, repo, _ = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))

    def expire(lease):
        with admin.begin() as db:
            db.execute(text("""
                UPDATE scan_executions SET claimed_at=clock_timestamp()-interval '2 minutes',
                    lease_expires_at=clock_timestamp()-interval '1 minute' WHERE lease_id=:lease
            """), {"lease": lease.lease_id})

    first = a.claim(org)
    expire(first)
    assert not a.complete(first) and not a.fail(first, "timeout")
    assert a.renew(first) is None and not a.retry(first, "worker_error", 0)
    assert not b.expire_exhausted(first)
    second = b.claim(org)
    assert second.attempt == 2 and not a.complete(first)
    expire(second)
    third = a.claim(org)
    assert third.attempt == 3
    expire(third)
    assert b.claim(org) is None
    assert not a.complete(third) and not b.expire_exhausted(second)
    assert b.expire_exhausted(third) and not b.expire_exhausted(third)
    status = client.get(endpoint(org) + "/" + job["id"]).json()
    assert status["status"] == "failed" and status["execution"]["failure_reason"] == "lease_expired"


def test_claim_rollback_and_pending_cancel(client, workspace, queue_pair, admin):
    org, repo, _ = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))
    path = endpoint(org) + "/" + job["id"]
    with a.engine.connect() as db:
        txn = db.begin()
        rolled = db.execute(CLAIM, {"org": org, "seconds": 120}).mappings().one()
        assert b.claim(org) is None
        txn.rollback()
    assert client.get(path).json()["execution"]["attempt"] == 0
    assert client.post(path + "/cancel").status_code == 200
    assert client.post(path + "/cancel").status_code == 409
    assert b.claim(org) is None
    assert not a.complete(FixtureClaim.model_validate(rolled))
    assert submit(client, org, request(repo))["status"] == "cancelled"
    with admin.connect() as db:
        assert db.scalar(text("SELECT count(*) FROM audit_events WHERE resource_id=:job AND action='scan.cancelled'"),
                         {"job": job["id"]}) == 1


@pytest.mark.parametrize("order", ["claim_first", "cancel_first", "complete_first", "duplicate_cancel"])
def test_cancellation_races(client, workspace, queue_pair, admin, order):
    org, repo, owner = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))
    jid = UUID(job["id"])
    started = Queue()

    def cancel():
        try:
            with transaction(owner[0], org) as db:
                started.put(db.scalar(text("SELECT pg_backend_pid()")))
                record_event(db, org, db.get(User, owner[1]), "scan.cancelled", cancel_pending(db, org, jid))
                return 200
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=1) as pool:
        if order in ("claim_first", "complete_first"):
            lease = a.claim(org) if order == "complete_first" else None
            with a.engine.begin() as db:
                holding = db.scalar(text("SELECT pg_backend_pid()"))
                if lease is None:
                    lease = FixtureClaim.model_validate(db.execute(CLAIM, {"org": org, "seconds": 120}).mappings().one())
                else:
                    assert db.scalar(text("SELECT public.app_transition_fixture(:org,:job,:lease,'complete',0,NULL)"),
                                     {"org": org, "job": jid, "lease": lease.lease_id})
                future = pool.submit(cancel)
                pid = started.get(timeout=5)
                if order == "claim_first":
                    wait_for_blocker(db, pid, holding)
                    assert not future.done()
                else:
                    # The committed state was already running, so cancellation need not wait.
                    assert future.result(timeout=5) == 409
            assert future.result(timeout=10) == 409
            assert not b.complete(lease)
            assert a.complete(lease) == (order == "claim_first")
            assert client.get(endpoint(org) + "/" + job["id"]).json()["status"] == "completed"
        else:
            with transaction(owner[0], org) as db:
                holding = db.scalar(text("SELECT pg_backend_pid()"))
                record_event(db, org, db.get(User, owner[1]), "scan.cancelled", cancel_pending(db, org, jid))
                if order == "duplicate_cancel":
                    future = pool.submit(cancel)
                    wait_for_blocker(db, started.get(timeout=5), holding)
                    assert not future.done()
                else:
                    assert pool.submit(a.claim, org).result(timeout=5) is None
            if order == "duplicate_cancel":
                assert future.result(timeout=10) == 409
            assert b.claim(org) is None
            assert client.get(endpoint(org) + "/" + job["id"]).json()["status"] == "cancelled"
    assert stats(admin, org)[-1] == 0



def events(admin, job):
    with admin.connect() as db:
        return db.execute(text("""
            SELECT attempt, transition, reason, worker_subject FROM public.scan_execution_events
            WHERE scan_job_id=:job ORDER BY created_at, id
        """), {"job": job}).all()


def expire_lease(admin, claim):
    with admin.begin() as db:
        result = db.execute(text("""
            UPDATE scan_executions SET claimed_at=clock_timestamp()-interval '2 minutes',
                lease_expires_at=clock_timestamp()-interval '1 minute' WHERE lease_id=:lease
        """), {"lease": claim.lease_id})
        assert result.rowcount == 1


def test_admission_switch(client, workspace, queue_pair, admin, monkeypatch):
    org, repo, _ = workspace
    body = request(repo)
    monkeypatch.setattr(get_settings(), "fixture_simulation_enabled", False)
    before = stats(admin, org)
    assert client.post(endpoint(org), json=body).status_code == 403
    assert stats(admin, org) == before
    for model in (body["model"], None):
        job = submit(client, org, {**body, "execution": None, "model": model})
        assert job["execution"] is None
    monkeypatch.setattr(get_settings(), "fixture_simulation_enabled", True)
    job = submit(client, org, body)
    monkeypatch.setattr(get_settings(), "fixture_simulation_enabled", False)
    assert client.post(endpoint(org), json=body).status_code == 403
    claim = queue_pair[0].claim(org)
    assert str(claim.job_id) == job["id"] and queue_pair[0].complete(claim)


def test_runtime_cannot_backfill_binding(client, workspace, admin):
    org, repo, owner = workspace
    job = submit(client, org, {**request(repo), "execution": None})
    before = stats(admin, org)
    with pytest.raises(ProgrammingError) as denied:
        with transaction(owner[0], org) as db:
            db.execute(text("""
                INSERT INTO scan_executions (organization_id, scan_job_id, requester_id, kind,
                                             key_sha256, request_sha256)
                VALUES (:org, :job, :actor, 'fixture_simulation', repeat('a',64), repeat('b',64))
            """), {"org": org, "job": job["id"], "actor": owner[1]})
    assert denied.value.orig.sqlstate == "42501"
    assert stats(admin, org) == before


def test_abandoned_claim_discovery(client, workspace, queue_pair, admin):
    org, repo, _ = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))
    for attempt in range(1, 4):
        lease = a.claim(org)
        assert lease.attempt == attempt
        expire_lease(admin, lease)
    assert not a.complete(lease)
    a.engine.dispose()
    gate = Barrier(2, timeout=5)

    def recover(queue):
        gate.wait()
        return queue.recover_exhausted(org)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(recover, queue) for queue in (b, a)]
        assert sorted(f.result(timeout=10) for f in futures) == [False, True]
    assert not b.recover_exhausted(org) and not a.complete(lease)
    result = client.get(endpoint(org) + "/" + job["id"]).json()
    assert result["status"] == "failed" and result["execution"]["failure_reason"] == "lease_expired"
    rows = events(admin, job["id"])
    assert [row[:3] for row in rows] == [(1, "claim", None), (2, "reclaim", "lease_expired"),
                                         (3, "reclaim", "lease_expired"), (3, "expire", "lease_expired")]
    assert rows[-1].worker_subject in (a.engine.url.username, b.engine.url.username)


def test_machine_events_and_rollback(client, workspace, queue_pair, admin):
    column = ScanExecutionEvent.__table__.c.created_at
    assert column.default is None
    with admin.connect() as db:
        default = db.scalar(text("""
            SELECT column_default FROM information_schema.columns
            WHERE table_schema='public' AND table_name='scan_execution_events' AND column_name='created_at'
        """))
        assert str(column.server_default.arg.compile(dialect=db.dialect)) == default == "clock_timestamp()"
    org, repo, _ = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))
    jid = job["id"]
    with a.engine.connect() as db:
        txn = db.begin()
        db.execute(CLAIM, {"org": org, "seconds": 120}).one()
        txn.rollback()
    assert events(admin, jid) == []
    first = a.claim(org)
    assert a.renew(first) and not b.complete(first)
    assert a.retry(first, "timeout", 0)
    second = b.claim(org)
    assert not a.complete(first)
    with b.engine.connect() as db:
        txn = db.begin()
        assert db.scalar(text("SELECT public.app_transition_fixture(:org,:job,:lease,'complete',0,NULL)"),
                         {"org": org, "job": jid, "lease": second.lease_id})
        txn.rollback()
    assert [r.transition for r in events(admin, jid)] == ["claim", "retry", "claim"]
    assert b.complete(second) and not b.complete(second)
    assert events(admin, jid) == [(1, "claim", None, a.engine.url.username),
                                  (1, "retry", "timeout", a.engine.url.username),
                                  (2, "claim", None, b.engine.url.username),
                                  (2, "complete", None, b.engine.url.username)]
    failed = submit(client, org, request(repo, "terminal-failure-01"))
    lease = a.claim(org)
    assert a.fail(lease, "worker_error") and not a.complete(lease)
    assert events(admin, failed["id"])[-1][:3] == (1, "fail", "worker_error")


@pytest.mark.parametrize("source", ["organization_inactive", "repository_archived"])
def test_ineligible_source_disposition(client, workspace, queue_pair, admin, source):
    org, repo, _ = workspace
    a, b = queue_pair
    running = submit(client, org, request(repo))
    lease = a.claim(org)
    pending = submit(client, org, request(repo, "pending-fixture-002"))
    if source == "repository_archived":
        assert client.post(f"/api/v1/organizations/{org}/repositories/{repo}/archive").status_code == 200
    else:
        with admin.begin() as db:
            db.execute(text("UPDATE organizations SET status='suspended' WHERE id=:org"), {"org": org})
        assert client.get(endpoint(org)).status_code == 403
    assert b.claim(org) is None and a.renew(lease) is None
    assert not a.complete(lease) and not a.retry(lease, "timeout", 0)
    assert b.retire_ineligible(org) and not b.retire_ineligible(org)
    assert events(admin, pending["id"])[-1][:3] == (0, "retire", source)
    expire_lease(admin, lease)
    assert b.claim(org) is None and not b.recover_exhausted(org)
    assert b.retire_ineligible(org) and not b.retire_ineligible(org)
    assert events(admin, running["id"])[-1][:3] == (1, "retire", source)
    with admin.connect() as db:
        assert db.execute(text("SELECT status FROM scan_jobs WHERE id=:job"), {"job": running["id"]}).one() == ("failed",)
        assert db.execute(text("SELECT status FROM scan_jobs WHERE id=:job"), {"job": pending["id"]}).one() == ("cancelled",)
        assert db.scalar(text("SELECT count(*) FROM scan_bindings WHERE organization_id=:org"), {"org": org}) == 2


def test_revocation(client, workspace, queue_pair, admin):
    org, repo, _ = workspace
    a, b = queue_pair
    job = submit(client, org, request(repo))
    claim = a.claim(org)
    with admin.begin() as db:
        db.execute(text("DELETE FROM fixture_worker_scopes WHERE organization_id=:org AND worker_subject=:name"),
                   {"org": org, "name": a.engine.url.username})
    for action in (lambda: a.claim(org), lambda: a.renew(claim), lambda: a.complete(claim),
                   lambda: a.recover_exhausted(org), lambda: a.retire_ineligible(org)):
        with pytest.raises(ProgrammingError) as denied:
            action()
        assert denied.value.orig.sqlstate == "42501"
    assert len(events(admin, job["id"])) == 1
    expire_lease(admin, claim)
    new = b.claim(org)
    assert new.attempt == 2 and b.complete(new)


def test_effective_denials(client, workspace, queue_pair, admin):
    org, repo, owner = workspace
    a = queue_pair[0]
    job = submit(client, org, request(repo))
    lease = a.claim(org)
    for sql in ("SELECT commit_sha FROM scan_jobs", "SELECT provenance FROM scan_bindings",
                "SELECT lease_id FROM scan_executions", "SELECT worker_subject FROM scan_execution_events",
                "SELECT * FROM users", "SELECT * FROM repositories", "SELECT * FROM findings",
                "UPDATE repositories SET status='archived' WHERE false", "UPDATE scan_jobs SET status='failed' WHERE false",
                "DELETE FROM scan_execution_events WHERE false", "UPDATE scan_bindings SET provenance='{}' WHERE false",
                "INSERT INTO findings DEFAULT VALUES", "SET ROLE vulnintel_queue_owner"):
        with pytest.raises(ProgrammingError) as denied:
            with a.engine.begin() as db:
                db.execute(text(sql))
        assert denied.value.orig.sqlstate == "42501"
    for sql in ("SELECT * FROM scan_execution_events", "UPDATE scan_execution_events SET reason=NULL WHERE false",
                "SELECT public.app_recover_fixture(:org,false)", "UPDATE scan_executions SET attempt=0 WHERE false"):
        with pytest.raises(ProgrammingError) as denied:
            with transaction(owner[0], org) as db:
                db.execute(text(sql), {"org": org})
        assert denied.value.orig.sqlstate == "42501"
    with admin.begin() as db:
        db.execute(text("SET LOCAL ROLE vulnintel_queue_owner"))
        for table in ("repositories", "organizations", "scan_jobs", "scan_executions", "scan_execution_events"):
            assert not db.scalar(text("SELECT has_table_privilege(current_user,:table,'UPDATE')"), {"table": table})
        for table, col in (("repositories", "url"), ("scan_jobs", "commit_sha"), ("scan_executions", "key_sha256")):
            assert not db.scalar(text("SELECT has_column_privilege(current_user,:table,:col,'SELECT')"),
                                 {"table": table, "col": col})
        assert not db.scalar(text("SELECT has_any_column_privilege(current_user,'scan_execution_events','UPDATE')"))
    assert a.complete(lease) and len(events(admin, job["id"])) == 2
