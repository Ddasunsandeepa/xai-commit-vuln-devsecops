"""Phase 4C.1 synthetic requests and disposable PostgreSQL checks."""
from pathlib import Path
from hashlib import sha1
from types import MappingProxyType
from unittest.mock import Mock
from uuid import UUID, uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from app.api.tenants import create_scan
from app.core.database import get_db, get_engine, set_context
from app.intelligence import commit_binding as binding
from app.intelligence.registry import get_registry
from app.intelligence.scientific_registry import parse_json, pinned_blob
from app.main import app
from app.models.domain import AuditEvent, Repository, ScanBinding, ScanJob, User
from app.schemas.api import ModelSelection, ScanCreate
from test_foundation import identify, organization

ORG = UUID(int=2)
REPO = UUID(int=1)
MODEL = {"candidate": "graphcodebert_code", "version": "e12-original-v1", "mode": "code"}
REQUEST = {"repository_id": str(REPO), "commit_sha": binding.COMMIT_SHA, "model": MODEL}
REPOSITORY = {"provider": "other", "external_id": binding.FIXTURE_ID, "url": binding.FIXTURE_URL,
              "default_branch": "main", "name": "Synthetic fixture"}


@pytest.fixture
def repo():
    return Repository(id=REPO, organization_id=ORG, status="active", **REPOSITORY)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def select_model(**overrides):
    return ModelSelection(**{**MODEL, **overrides})


def test_digest_and_pins(repo):
    source = binding.resolve_input(repo, binding.COMMIT_SHA, select_model())
    assert source.digest() == "5267e3850e8f54a64460e3c70f5b418ce3823c999df9340f7a432359fa00fc38"
    assert binding.resolve_input(repo, binding.COMMIT_SHA.upper(), select_model()) == source
    for field, value in (("message", "different"), ("patch", "other"), ("mode", "combined"),
                         ("organization_id", uuid4()), ("repository_id", uuid4()), ("parent_sha", "b" * 40)):
        assert source.model_copy(update={field: value}).digest() != source.digest()
    assert source.parent_sha == binding.ROOT_SHA
    assert source.patch.endswith("+value = 2\n")
    assert source.detected_languages == ("Python",)


def test_embedded_commit_identities():
    def object_id(kind, raw):
        return sha1(f"{kind} {len(raw)}\0".encode() + raw).hexdigest()

    parent = None
    for identifier, content in ((binding.ROOT_SHA, b"value = 1\n"), (binding.COMMIT_SHA, b"value = 2\n")):
        entry = binding.COMMITS[identifier]
        blob = object_id("blob", content)
        tree = object_id("tree", b"100644 sample.py\0" + bytes.fromhex(blob))
        author = "Fixture <fixture@example.invalid> 1700000000 +0000"
        header = f"tree {tree}\n" + (f"parent {parent}\n" if parent else "")
        raw = f"{header}author {author}\ncommitter {author}\n\n{entry.message}".encode()
        assert entry.parents == ((parent,) if parent else ())
        assert object_id("commit", raw) == identifier
        parent = identifier


def test_catalog_drift_rejected(repo):
    registry = get_registry().model_copy(update={"registry_version": "unreviewed"})
    with pytest.raises(HTTPException, match="Authoritative catalog mapping unavailable"):
        binding.bind(repo, binding.COMMIT_SHA, select_model(), registry)


def test_authoritative_projection():
    authoritative = parse_json(pinned_blob("transformers"))
    records = {r["candidate"]: r for r in authoritative["candidates"]}
    assert binding.PINS.keys() == records.keys()
    attestation = parse_json((Path(__file__).parents[2] / "inference-runtime/label-attestation.v1.json").read_bytes())
    for name, pin in binding.PINS.items():
        record = records[name]
        assert pin.mode == record["input_mode"]
        assert pin.catalog_id == "codejit-" + name.replace("_", "-")
        assert pin.preprocessing_sha256 == attestation["source_sha256"][f"src/train_codejit_{record['family']}.py"]
        assert pin.runtime_sha256.model_dump(by_alias=True) == {
            row["relative_path"].split("/")[-1]: row["sha256"]
            for row in record["bundle_files"] if "/best_model/" in row["relative_path"]
        }


@pytest.mark.parametrize("name", binding.PINS)
def test_all_authoritative_bindings(repo, name):
    pin = binding.PINS[name]
    result = binding.bind(repo, binding.COMMIT_SHA, select_model(candidate=name, mode=pin.mode), get_registry())
    assert result["model"]["candidate"] == name
    assert result["model"]["scope"] == "commit_model"
    assert result["model"]["version"] == "e12-original-v1"
    assert result["summary"]["compatibility"] == "insufficient_evidence"
    assert result["summary"]["inference_readiness"] == "disabled"
    assert result["summary"]["deployment"] == "unavailable"
    assert result["summary"]["development_compatibility"] == "verified"
    assert result["summary"]["state"] == "awaiting_eligible_executor"
    assert {"message", "patch", "score", "findings"}.isdisjoint(result["input"])


def test_unsupported_language(repo):
    registry = get_registry()
    records = tuple(m.model_copy(update={"compatible_languages": ("C",)}) if
                    m.model_id == "codejit-graphcodebert-code" else m for m in registry.models)
    with pytest.raises(HTTPException, match="Unsupported language"):
        binding.bind(repo, binding.COMMIT_SHA, select_model(), registry.model_copy(update={"models": records}))


@pytest.mark.parametrize("changes,status,reason", [
    ({"candidate": "unknown"}, 404, "Unknown candidate"),
    ({"version": "old"}, 409, "Candidate version mismatch"),
    ({"mode": "combined"}, 422, "Unsupported input mode"),
])
def test_invalid_selection(repo, changes, status, reason):
    with pytest.raises(HTTPException, match=reason) as error:
        binding.bind(repo, binding.COMMIT_SHA, select_model(**changes), get_registry())
    assert error.value.status_code == status


@pytest.mark.parametrize("field,value,status", [
    ("status", "archived", 409), ("provider", "github", 404),
    ("external_id", "other", 404), ("url", "https://example.invalid/other", 404),
    ("default_branch", "other", 404),
])
def test_repository_rejection(repo, field, value, status):
    setattr(repo, field, value)
    with pytest.raises(HTTPException) as error:
        binding.bind(repo, binding.COMMIT_SHA, select_model(), get_registry())
    assert error.value.status_code == status


@pytest.mark.parametrize("sha,status", [("b"*40, 404), ("f"*64, 404), (binding.ROOT_SHA, 422)])
def test_commit_rejection(repo, sha, status):
    with pytest.raises(HTTPException) as error:
        binding.resolve_input(repo, sha, select_model())
    assert error.value.status_code == status


@pytest.mark.parametrize("changes,mode", [
    ({"parents": (binding.ROOT_SHA, "c"*40)}, "code"), ({"parents": ("c"*40,)}, "code"),
    ({"message": ""}, "combined"), ({"message": "  "}, "message"),
    ({"patch": ""}, "code"), ({"patch": ""}, "combined"),
    ({"message": "é"*32769}, "message"), ({"patch": "x"*2097153}, "code"),
])
def test_invalid_fixture_input(repo, monkeypatch, changes, mode):
    from dataclasses import replace
    original = binding.COMMITS[binding.COMMIT_SHA]
    entries = {**binding.COMMITS, binding.COMMIT_SHA: replace(original, **changes)}
    monkeypatch.setattr(binding, "COMMITS", MappingProxyType(entries))
    with pytest.raises(HTTPException) as error:
        binding.resolve_input(repo, binding.COMMIT_SHA, select_model(candidate=f"graphcodebert_{mode}", mode=mode))
    assert error.value.status_code == 422


def test_invalid_request_rejected_without_echo(client):
    identify("bad-request")
    db = Mock(spec=Session)
    db.scalar.return_value.role = "owner"
    db.get.return_value.status = "active"
    app.dependency_overrides[get_db] = lambda: db
    for changes in ({"commit_sha": "private-value"}, {"path": "private-value"},
                    {"model": {**MODEL, "mode": "function"}}, {"model": {"candidate": "graphcodebert_code"}}):
        response = client.post(f"/api/v1/organizations/{ORG}/scan-jobs", json={**REQUEST, **changes})
        assert response.status_code == 422 and "private-value" not in response.text


def test_request_persistence_without_execution(repo, caplog):
    db = Mock(spec=Session)
    db.scalar.return_value = repo
    actor = User(id=uuid4())
    item = create_scan(ORG, ScanCreate(**REQUEST), actor, db, get_registry())
    assert isinstance(item, ScanJob) and isinstance(item.binding_record, ScanBinding)
    assert item.binding_record.requester_id == actor.id
    assert item.binding["candidate"] == "graphcodebert_code"
    event = db.add.call_args_list[-1].args[0]
    assert isinstance(event, AuditEvent) and event.action == "scan.bound"
    assert event.sanitized_metadata == {}
    assert db.add.call_count == 2
    for value in ("Update fixture value", "value = 2"):
        assert value not in caplog.text and value not in str(item.binding_record.provenance)
    db.scalar.return_value = None
    with pytest.raises(HTTPException, match="Resource not found"):
        create_scan(ORG, ScanCreate(**REQUEST), actor, db, get_registry())


def test_catalog_and_legacy_scan(client):
    identify("registry")
    models = client.get("/api/v1/models").json()["models"]
    assert {m["binding_candidate"] for m in models if m["binding_candidate"]} == binding.PINS.keys()
    assert all(m["inference_readiness"] == "disabled" for m in models)
    assert ScanCreate(repository_id=REPO, commit_sha="a"*40).model is None


@pytest.mark.integration
def test_real_binding_and_isolation(client, caplog):
    principal = identify("fixture-" + uuid4().hex)
    tenant = organization(client)
    other = organization(client)
    base = f"/api/v1/organizations/{tenant}"
    repo = client.post(base + "/repositories", json=REPOSITORY).json()["id"]
    request = {**REQUEST, "repository_id": repo}
    assert client.post(f"/api/v1/organizations/{other}/scan-jobs", json=request).status_code == 404
    assert client.post(base + "/scan-jobs", json={**request, "commit_sha": "f" * 40}).status_code == 404
    response = client.post(base + "/scan-jobs", json=request)
    assert response.status_code == 201, response.text
    item = response.json()
    assert item["binding"]["inference_readiness"] == "disabled" and item["status"] == "pending"
    assert "score" not in response.text and "findings" not in response.text
    assert "Update fixture value" not in caplog.text and "value = 2" not in caplog.text
    url = base + "/scan-jobs/" + item["id"]
    assert client.get(url).json() == item
    assert client.get(base + "/scan-jobs").json() == [item]
    assert client.get(f"/api/v1/organizations/{other}/scan-jobs/{item['id']}").status_code == 404
    with Session(get_engine()) as db, db.begin():
        set_context(db, principal, tenant)
        assert db.scalar(text("SELECT count(*) FROM findings")) == 0
        assert db.scalar(text("SELECT count(*) FROM audit_events WHERE action='scan.bound' AND resource_id=:id"),
                         {"id": item["id"]}) == 1
        record = db.get(ScanBinding, (UUID(tenant), UUID(item["id"])))
        assert record.requester_id == db.scalar(text("SELECT app_actor_id()"))
        assert record.provenance["summary"]["input_sha256"] == item["binding"]["input_sha256"]
        set_context(db, principal, other)
        assert db.scalar(text("SELECT count(*) FROM scan_bindings")) == 0
    with pytest.raises(ProgrammingError):
        with Session(get_engine()) as db, db.begin():
            set_context(db, principal, tenant)
            db.execute(text("UPDATE scan_bindings SET provenance='{}'"))
    with pytest.raises(ProgrammingError):
        with Session(get_engine()) as db, db.begin():
            set_context(db, principal, tenant)
            db.execute(text("""
                INSERT INTO scan_bindings (organization_id, scan_job_id, requester_id, provenance)
                SELECT :other, scan_job_id, requester_id, provenance FROM scan_bindings
            """), {"other": other})
    assert client.post(base + "/scan-jobs", json={**request, "model": None}).json()["binding"] is None
    assert client.post(url + "/cancel").json()["binding"]["state"] == "cancelled"
    assert client.post(base + f"/repositories/{repo}/archive").status_code == 200
    assert client.post(base + "/scan-jobs", json=request).status_code == 409
