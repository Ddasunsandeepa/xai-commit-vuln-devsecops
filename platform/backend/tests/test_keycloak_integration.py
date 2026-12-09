"""Real identity integration, with secret-safe failure reporting."""
import sys
import uuid
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from identity_client import local_secrets, pkce_login
from app.main import app
pytestmark=pytest.mark.identity

def test_real_pkce_and_tenant_workflow():
    assert not app.dependency_overrides
    values=local_secrets()
    alice=pkce_login("alice",values["DEV_ALICE_PASSWORD"])
    bob=pkce_login("bob",values["DEV_BOB_PASSWORD"])
    a={"Authorization":"Bearer "+alice["access_token"]}
    b={"Authorization":"Bearer "+bob["access_token"]}
    with TestClient(app) as client:
        def request(method,path,headers,status,**kwargs):
            __tracebackhide__=True
            response=getattr(client,method)(path,headers=headers,**kwargs)
            if response.status_code!=status:
                raise AssertionError(f"{method.upper()} {path}: expected {status}, got {response.status_code}")
            return response.json()
        request("get","/api/v1/me",a,200)
        bob_id=request("get","/api/v1/me",b,200)["id"]
        org=request("post","/api/v1/organizations",a,201,json={"name":"Real OIDC synthetic team","slug":"oidc-"+uuid.uuid4().hex})["id"]
        base=f"/api/v1/organizations/{org}"
        request("get",base,b,403)
        repo=request("post",base+"/repositories",a,201,json={"name":"Synthetic OIDC repo","provider":"github","external_id":uuid.uuid4().hex,"url":"https://example.invalid/synthetic"})["id"]
        body={"repository_id":repo,"commit_sha":"a"*40}
        job=request("post",base+"/scan-jobs",a,201,json=body)
        assert job["status"]=="pending"
        request("post",base+"/memberships",a,201,json={"user_id":bob_id,"role":"viewer"})
        request("get",base+"/repositories",b,200)
        request("post",base+"/scan-jobs",b,403,json=body)
        other=request("post","/api/v1/organizations",b,201,json={"name":"Bob synthetic team","slug":"bob-"+uuid.uuid4().hex})["id"]
        request("get",f"/api/v1/organizations/{other}",a,403)
        request("get",f"/api/v1/organizations/{other}/repositories/{repo}",b,404)
        request("get","/api/v1/me",{},401)
        request("get","/api/v1/me",{"Authorization":"Bearer invalid"},401)
        request("get","/api/v1/me",{"Authorization":"Bearer "+alice["id_token"]},401)


def test_real_browser_client_requires_pkce_and_disallows_password_grant():
    import httpx
    from identity_client import ISSUER,REDIRECT
    with httpx.Client(timeout=10,trust_env=False,follow_redirects=False) as client:
        response=client.post(ISSUER+"/protocol/openid-connect/token",data={"grant_type":"password","client_id":"vulnintel-web","username":"unused","password":"not-a-real-password"})
        assert response.status_code==400
        assert response.json().get("error")=="unauthorized_client"
        response=client.get(ISSUER+"/protocol/openid-connect/auth",params={"client_id":"vulnintel-web","response_type":"code","redirect_uri":REDIRECT,"scope":"openid","state":"synthetic"})
        from urllib.parse import urlsplit,parse_qs
        assert response.status_code==302
        callback=urlsplit(response.headers["location"])
        assert (callback.scheme,callback.netloc,callback.path)==("http","127.0.0.1:8765","/callback")
        query=parse_qs(callback.query)
        assert query.get("error")==["invalid_request"]
        assert "code" not in query
