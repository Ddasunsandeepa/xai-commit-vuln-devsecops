"""Development-only real Authorization Code + PKCE helpers; never print credentials."""
import base64
import hashlib
import logging
import secrets
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urlsplit, parse_qs
import httpx
from dotenv import dotenv_values

logging.getLogger("httpx").setLevel(logging.WARNING)
ISSUER = "http://127.0.0.1:8180/realms/vulnintel"
REDIRECT = "http://127.0.0.1:8765/callback"

class LoginForm(HTMLParser):
    def __init__(self):
        super().__init__(); self.action = None; self.fields = {}
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "kc-form-login":
            self.action = attrs.get("action")
        if tag == "input" and attrs.get("type") == "hidden" and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value", "")

def local_secrets():
    return dotenv_values(Path(__file__).resolve().parents[2] / "infrastructure/docker/.env")

def provision_users(rotate_passwords=False):
    __tracebackhide__ = True
    values = local_secrets()
    if rotate_passwords:
        env_path = Path(__file__).resolve().parents[2] / "infrastructure/docker/.env"
        lines = env_path.read_text().splitlines()
        for key in ("DEV_ALICE_PASSWORD", "DEV_BOB_PASSWORD"):
            values[key] = secrets.token_urlsafe(32)
            lines = [f"{key}={values[key]}" if line.startswith(key+"=") else line for line in lines]
        env_path.write_text("\n".join(lines)+"\n")
    with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
        response = client.post("http://127.0.0.1:8180/realms/master/protocol/openid-connect/token", data={"grant_type":"password", "client_id":"admin-cli", "username":values["KEYCLOAK_ADMIN_USERNAME"], "password":values["KEYCLOAK_ADMIN_PASSWORD"]})
        if response.status_code != 200:
            raise RuntimeError("Local Keycloak administration authentication failed")
        headers = {"Authorization":"Bearer " + response.json()["access_token"]}
        # Reconcile only the two managed clients; never delete/reset the realm or users.
        import json
        realm_url = "http://127.0.0.1:8180/admin/realms/vulnintel"
        realm = json.loads((Path(__file__).resolve().parents[2]/"infrastructure/docker/keycloak/vulnintel-realm.json").read_text())
        scopes_response = client.get(realm_url+"/client-scopes",headers=headers)
        if scopes_response.status_code != 200:
            raise RuntimeError("Cannot resolve realm client scopes")
        scopes = {item["name"]:item["id"] for item in scopes_response.json()}
        for configured in realm["clients"]:
            response = client.get(realm_url+"/clients",params={"clientId":configured["clientId"]},headers=headers)
            if response.status_code != 200 or len(response.json()) != 1:
                raise RuntimeError("Expected managed client is missing")
            existing = response.json()[0]
            payload = dict(configured)
            for mapper in payload.get("protocolMappers",[]):
                prior = next((m for m in existing.get("protocolMappers",[]) if m["name"]==mapper["name"]),None)
                if prior:mapper["id"]=prior["id"]
            response = client.put(realm_url+"/clients/"+existing["id"],headers=headers,json=payload)
            if response.status_code != 204:
                raise RuntimeError("Managed client configuration failed")
            for scope in configured.get("defaultClientScopes",[]):
                response=client.put(realm_url+"/clients/"+existing["id"]+"/default-client-scopes/"+scopes[scope],headers=headers)
                if response.status_code != 204:
                    raise RuntimeError("Managed default scope configuration failed")
        base = realm_url + "/users"
        for name, password_key in (("alice", "DEV_ALICE_PASSWORD"), ("bob", "DEV_BOB_PASSWORD")):
            response = client.get(base, params={"username":name, "exact":"true"}, headers=headers)
            if response.status_code != 200:
                raise RuntimeError("Cannot inspect synthetic users")
            existing = response.json()
            if existing and rotate_passwords:
                reset = client.put(base+"/"+existing[0]["id"]+"/reset-password", headers=headers, json={"type":"password","value":values[password_key],"temporary":False})
                if reset.status_code != 204:
                    raise RuntimeError("Synthetic password rotation failed")
            if not existing:
                response = client.post(base, headers=headers, json={"username":name,"enabled":True,"email":name+"@example.invalid","emailVerified":True,"firstName":name.title(),"lastName":"Synthetic","requiredActions":[],"credentials":[{"type":"password","value":values[password_key],"temporary":False}]})
                if response.status_code != 201:
                    raise RuntimeError("Synthetic user provisioning failed")
    print("Synthetic alice/bob identities provisioned; no secrets displayed.")

def pkce_login(username, password):
    __tracebackhide__ = True
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)
    params = {"client_id":"vulnintel-web","response_type":"code","redirect_uri":REDIRECT,"scope":"openid profile email","state":state,"nonce":nonce,"code_challenge":challenge,"code_challenge_method":"S256"}
    with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
        response = client.get(ISSUER + "/protocol/openid-connect/auth", params=params)
        form = LoginForm(); form.feed(response.text)
        if response.status_code != 200 or not form.action:
            raise RuntimeError("Keycloak authorization login form unavailable")
        action = urlsplit(form.action)
        if (action.scheme,action.hostname,action.port) != ("http","127.0.0.1",8180):
            raise RuntimeError("Unexpected login origin")
        # Browsers treat loopback as a secure context; httpx's RFC cookie jar does not.
        # Replay only realm cookies, only to the fixed validated loopback action above.
        cookies = "; ".join(f"{c.name}={c.value}" for c in client.cookies.jar if c.domain == "127.0.0.1" and action.path.startswith(c.path))
        response = client.post(form.action,data=form.fields|{"username":username,"password":password,"credentialId":""},headers={"Cookie":cookies})
        location = response.headers.get("location", "")
        callback = urlsplit(location)
        if response.status_code not in (302,303) or (callback.scheme,callback.netloc,callback.path) != ("http","127.0.0.1:8765","/callback"):
            raise RuntimeError(f"Keycloak login callback failed: status={response.status_code}, path={callback.path}")
        query = parse_qs(callback.query)
        if query.get("state") != [state] or "code" not in query:
            raise RuntimeError("Invalid authorization callback state")
        response = client.post(ISSUER+"/protocol/openid-connect/token",data={"grant_type":"authorization_code","client_id":"vulnintel-web","redirect_uri":REDIRECT,"code":query["code"][0],"code_verifier":verifier})
        if response.status_code != 200:
            raise RuntimeError("PKCE token exchange failed")
        tokens = response.json()
        # Validate the ID token before returning the API token; never use it as API authorization.
        import jwt
        key = jwt.PyJWKClient(ISSUER+"/protocol/openid-connect/certs").get_signing_key_from_jwt(tokens["id_token"])
        identity = jwt.decode(tokens["id_token"],key.key,algorithms=["RS256"],audience="vulnintel-web",issuer=ISSUER,options={"require":["exp","iat","sub","iss","aud","nonce"]})
        if identity["nonce"] != nonce:
            raise RuntimeError("Invalid ID token nonce")
        return tokens

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--rotate-dev-passwords",action="store_true")
    args=parser.parse_args()
    provision_users(rotate_passwords=args.rotate_dev_passwords)
