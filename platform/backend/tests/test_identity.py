from datetime import datetime, timezone, timedelta
from unittest.mock import Mock
import pytest
import jwt
from app.core.config import Settings
from app.core import auth

BASE={"database_url":"postgresql+psycopg://synthetic:synthetic@localhost/test", "redis_url":"redis://localhost", "oidc_issuer":"https://issuer.invalid/realms/vulnintel", "oidc_jwks_url":"https://issuer.invalid/realms/vulnintel/protocol/openid-connect/certs", "oidc_audience":"api", "oidc_allow_loopback_http":False}

@pytest.mark.parametrize("host",["localhost","127.0.0.1","[::1]"])
def test_explicit_loopback_configuration(host):
    config=BASE|{"environment":"development","oidc_allow_loopback_http":True,"oidc_issuer":f"http://{host}:8180/realms/vulnintel","oidc_jwks_url":f"http://{host}:8180/realms/vulnintel/protocol/openid-connect/certs"}
    assert Settings(**config).oidc_allow_loopback_http
    with pytest.raises(ValueError):Settings(**(config|{"oidc_allow_loopback_http":False}))
    with pytest.raises(ValueError):Settings(**(config|{"environment":"production"}))

@pytest.mark.parametrize("issuer,jwks",[
("http://example.com/realms/vulnintel","http://example.com/realms/vulnintel/protocol/openid-connect/certs"),
("http://127.0.0.1.evil.invalid/realms/vulnintel","http://127.0.0.1.evil.invalid/realms/vulnintel/protocol/openid-connect/certs"),
("http://0.0.0.0:8180/realms/vulnintel","http://0.0.0.0:8180/realms/vulnintel/protocol/openid-connect/certs"),
("https://issuer.invalid/realms/vulnintel","https://evil.invalid/certs"),
("https://user:pass@issuer.invalid/realms/vulnintel","https://issuer.invalid/realms/vulnintel/protocol/openid-connect/certs"),
("https://issuer.invalid/realms/vulnintel/","https://issuer.invalid/realms/vulnintel/protocol/openid-connect/certs"),
])
def test_unsafe_oidc_urls_rejected(issuer,jwks):
    with pytest.raises(ValueError):Settings(**(BASE|{"environment":"development","oidc_allow_loopback_http":True,"oidc_issuer":issuer,"oidc_jwks_url":jwks}))

@pytest.fixture
def signed_identity(monkeypatch):
    from cryptography.hazmat.primitives.asymmetric import rsa
    key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    monkeypatch.setattr(auth,"get_settings",lambda:Settings(**BASE))
    monkeypatch.setattr(auth,"jwks_client",lambda url:Mock(get_signing_key_from_jwt=lambda token:Mock(key=key.public_key())))
    claims={"typ":"Bearer","iss":BASE["oidc_issuer"],"aud":"api","sub":"synthetic","iat":datetime.now(timezone.utc),"exp":datetime.now(timezone.utc)+timedelta(minutes=5)}
    return key,claims

@pytest.mark.parametrize("claim",["iss","aud","sub","exp","iat"])
def test_missing_claim_rejected(signed_identity,claim):
    key,claims=signed_identity
    claims.pop(claim)
    token=jwt.encode(claims,key,algorithm="RS256")
    with pytest.raises(auth.HTTPException) as exc:
        auth.get_principal(auth.HTTPAuthorizationCredentials(scheme="Bearer",credentials=token))
    assert exc.value.status_code==401

@pytest.mark.parametrize("typ",["ID",None])
def test_id_tokens_rejected(signed_identity,typ):
    key,claims=signed_identity;claims["typ"]=typ
    with pytest.raises(auth.HTTPException) as exc:
        auth.get_principal(auth.HTTPAuthorizationCredentials(scheme="Bearer",credentials=jwt.encode(claims,key,algorithm="RS256")))
    assert exc.value.status_code==401

def test_unsupported_algorithm(signed_identity):
    _,claims=signed_identity
    token=jwt.encode(claims,"synthetic-hmac-test-key-at-least-32-bytes",algorithm="HS256")
    with pytest.raises(auth.HTTPException) as exc:auth.get_principal(auth.HTTPAuthorizationCredentials(scheme="Bearer",credentials=token))
    assert exc.value.status_code==401

def test_jwks_connection_failure(signed_identity,monkeypatch):
    key,claims=signed_identity
    monkeypatch.setattr(auth,"jwks_client",lambda url:Mock(get_signing_key_from_jwt=Mock(side_effect=jwt.PyJWKClientConnectionError("private failure detail"))))
    with pytest.raises(auth.HTTPException) as exc:auth.get_principal(auth.HTTPAuthorizationCredentials(scheme="Bearer",credentials=jwt.encode(claims,key,algorithm="RS256")))
    assert exc.value.status_code==503
    assert "private" not in exc.value.detail

def test_swagger_uses_pkce():
    from app.main import app
    assert app.swagger_ui_init_oauth["usePkceWithAuthorizationCodeGrant"] is True
    schema=app.openapi()["components"]["securitySchemes"]["KeycloakPKCE"]
    assert "authorizationCode" in schema["flows"]


def test_jwks_cache_and_unknown_kid_rotation(monkeypatch):
    import io,json
    from cryptography.hazmat.primitives.asymmetric import rsa
    old=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    new=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    def document(key,kid):
        jwk=jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(),as_dict=True)
        return json.dumps({"keys":[jwk|{"kid":kid,"use":"sig","alg":"RS256"}]}).encode()
    docs=[document(old,"old"),document(new,"new")]
    calls=[]
    def fetch(*args,**kwargs):
        calls.append(True)
        return io.BytesIO(docs[len(calls)-1])
    monkeypatch.setattr("urllib.request.build_opener",lambda *args:Mock(open=fetch))
    client=jwt.PyJWKClient("https://trusted.invalid/certs",lifespan=300,cache_keys=False)
    token=jwt.encode({"sub":"synthetic"},old,algorithm="RS256",headers={"kid":"old"})
    assert client.get_signing_key_from_jwt(token).key_id=="old"
    assert client.get_signing_key_from_jwt(token).key_id=="old"
    assert len(calls)==1
    rotated=jwt.encode({"sub":"synthetic"},new,algorithm="RS256",headers={"kid":"new"})
    with pytest.raises(jwt.PyJWKClientError):
        client.get_signing_key_from_jwt(rotated)
    assert len(calls)==1
    client._last_successful_fetch -= 31
    assert client.get_signing_key_from_jwt(rotated).key_id=="new"
    assert len(calls)==2
