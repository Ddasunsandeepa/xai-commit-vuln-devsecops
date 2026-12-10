import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core.auth import get_principal
from test_foundation import identify, organization

def test_self_memberships_requires_authentication():
    with TestClient(app) as client:assert client.get("/api/v1/me/memberships").status_code==401

@pytest.mark.integration
def test_self_memberships_are_scoped_to_current_user():
    import uuid
    with TestClient(app) as client:
        first=identify("membership-ui-"+uuid.uuid4().hex)
        own=organization(client)
        identify("membership-outsider-"+uuid.uuid4().hex)
        other=organization(client)
        app.dependency_overrides[get_principal]=lambda:first
        response=client.get("/api/v1/me/memberships")
        assert response.status_code==200
        memberships=response.json()
        assert any(m["organization_id"]==own and m["role"]=="owner" for m in memberships)
        assert all(m["organization_id"]!=other for m in memberships)
    app.dependency_overrides.clear()
