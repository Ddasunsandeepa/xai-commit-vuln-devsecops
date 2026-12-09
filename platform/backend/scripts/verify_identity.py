"""Verify a running localhost API with real PKCE tokens, without printing secrets."""
import argparse
from urllib.parse import urlsplit
import httpx
from identity_client import local_secrets, pkce_login

def verify(base):
    __tracebackhide__ = True
    url=urlsplit(base)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.port not in (8001,8002) or url.path or url.query or url.fragment or url.username or url.password:
        raise RuntimeError("This development helper only targets localhost API ports 8001/8002")
    values=local_secrets()
    tokens=pkce_login("alice",values["DEV_ALICE_PASSWORD"])
    with httpx.Client(timeout=10,trust_env=False) as client:
        for route in ("/api/v1/health","/api/v1/ready"):
            if client.get(base+route).status_code != 200:raise RuntimeError("API infrastructure check failed")
        response=client.get(base+"/api/v1/me",headers={"Authorization":"Bearer "+tokens["access_token"]})
        if response.status_code!=200:raise RuntimeError("Live API rejected the real access token")
        response=client.get(base+"/api/v1/me",headers={"Authorization":"Bearer "+tokens["id_token"]})
        if response.status_code!=401:raise RuntimeError("Live API did not reject the ID token")
    print("Live API health/readiness passed; real PKCE access token accepted; ID token rejected. Tokens omitted.")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--api-url",default="http://127.0.0.1:8002")
    try:verify(parser.parse_args().api_url)
    except Exception:
        raise SystemExit("Identity verification failed; check local service/configuration. Secret details suppressed.") from None
