from dataclasses import dataclass
from uuid import UUID
from functools import lru_cache
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, OAuth2AuthorizationCodeBearer
from sqlalchemy import select
from app.core.config import get_settings
from app.core.database import get_db, set_context
from app.models.domain import User, OrganizationMembership, Organization

@dataclass(frozen=True)
class Principal:
    issuer: str
    subject: str
    email: str
    display_name: str

issuer = get_settings().oidc_issuer or "/identity-unconfigured"
oauth = OAuth2AuthorizationCodeBearer(
    authorizationUrl=issuer + "/protocol/openid-connect/auth",
    tokenUrl=issuer + "/protocol/openid-connect/token",
    scopes={"openid": "Identity", "profile": "Profile", "email": "Email"},
    scheme_name="KeycloakPKCE", auto_error=False,
)

def bearer(token: str | None = Depends(oauth)):
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token) if token else None

@lru_cache
def jwks_client(url):
    return jwt.PyJWKClient(url, timeout=5, cache_jwk_set=True, lifespan=300, cache_keys=False)

def get_principal(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if not credentials:
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    settings = get_settings()
    if not settings.oidc_issuer:
        raise HTTPException(503, "Identity provider is not configured")
    try:
        key = jwks_client(settings.oidc_jwks_url).get_signing_key_from_jwt(credentials.credentials)
        claims = jwt.decode(credentials.credentials, key.key, algorithms=settings.auth_algorithms, audience=settings.oidc_audience, issuer=settings.oidc_issuer, options={"require": ["exp", "iat", "sub", "iss", "aud"]})
        if claims.get("typ") != "Bearer":
            raise ValueError("API requires an access token")
        if not isinstance(claims["sub"], str) or not claims["sub"]:
            raise ValueError("Invalid subject")
        email = claims.get("email", "")
        name = claims.get("name", claims["sub"])
        if not isinstance(email, str) or len(email) > 320 or not isinstance(name, str) or len(name) > 200 or len(claims["sub"]) > 255:
            raise ValueError("Invalid profile")
        return Principal(claims["iss"], claims["sub"], email, name)
    except jwt.PyJWKClientConnectionError:
        raise HTTPException(503, "Identity key service unavailable") from None
    except (jwt.PyJWTError, ValueError):
        raise HTTPException(401, "Invalid access token", headers={"WWW-Authenticate": "Bearer"}) from None

def current_user(db, principal):
    set_context(db, principal)
    user = db.scalar(select(User).where(User.issuer == principal.issuer, User.subject == principal.subject))
    if user is None:
        user = User(issuer=principal.issuer, subject=principal.subject, email=principal.email, display_name=principal.display_name)
        db.add(user)
        db.flush()
    if not user.active:
        raise HTTPException(403, "Account inactive")
    return user

def require_roles(*roles):
    def authorize(organization_id: UUID, principal=Depends(get_principal), db=Depends(get_db)):
        user = current_user(db, principal)
        # Membership policy permits the authenticated user to resolve only their own memberships.
        membership = db.scalar(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id, OrganizationMembership.user_id == user.id))
        if membership is None or membership.role not in roles:
            raise HTTPException(403, "Organization access denied")
        set_context(db, principal, organization_id)
        organization = db.get(Organization, organization_id)
        if organization is None or organization.status != "active":
            raise HTTPException(403, "Organization unavailable")
        return user
    return authorize

READ_ROLES = ("owner", "admin", "analyst", "developer", "viewer")
WRITE_ROLES = ("owner", "admin", "analyst", "developer")
