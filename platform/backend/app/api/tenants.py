from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, text
from app.core.auth import get_principal, current_user, require_roles, READ_ROLES, WRITE_ROLES
from app.core.database import get_db, set_context
from app.models.domain import Organization, OrganizationMembership, Repository, ScanJob, ScanBinding
from app.intelligence.registry import Registry, get_registry
from app.intelligence.commit_binding import bind
from app.schemas.api import OrganizationCreate, OrganizationOut, MembershipCreate, MembershipOut, RepositoryCreate, RepositoryOut, ScanCreate, ScanOut, UserOut
from app.services.tenants import lock_scan_repository, record_event, scoped_get
from app.services.scan_queue import cancel_pending, simulation_request

router = APIRouter()

def page(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    return limit, offset

@router.get("/me", response_model=UserOut)
def me(principal=Depends(get_principal), db=Depends(get_db)):
    return current_user(db, principal)

@router.get("/me/memberships", response_model=list[MembershipOut])
def my_memberships(principal=Depends(get_principal), db=Depends(get_db), pagination=Depends(page)):
    user = current_user(db, principal)
    return list(db.scalars(select(OrganizationMembership).where(OrganizationMembership.user_id == user.id).order_by(OrganizationMembership.id).limit(pagination[0]).offset(pagination[1])))

@router.post("/organizations", response_model=OrganizationOut, status_code=201)
def create_org(body: OrganizationCreate, principal=Depends(get_principal), db=Depends(get_db)):
    user = current_user(db, principal)
    org_id = db.scalar(text("SELECT app_bootstrap_organization(:name, :slug)"), body.model_dump())
    set_context(db, principal, org_id)
    org = db.get(Organization, org_id)
    record_event(db, org_id, user, "organization.created", org)
    db.flush()
    return org

@router.get("/organizations", response_model=list[OrganizationOut])
def organizations(principal=Depends(get_principal), db=Depends(get_db), pagination=Depends(page)):
    current_user(db, principal)
    return list(db.scalars(select(Organization).order_by(Organization.id).limit(pagination[0]).offset(pagination[1])))

@router.get("/organizations/{organization_id}", response_model=OrganizationOut)
def organization(organization_id: UUID, actor=Depends(require_roles(*READ_ROLES)), db=Depends(get_db)):
    return db.get(Organization, organization_id)

@router.get("/organizations/{organization_id}/memberships", response_model=list[MembershipOut])
def memberships(organization_id: UUID, actor=Depends(require_roles("owner", "admin")), db=Depends(get_db), pagination=Depends(page)):
    return list(db.scalars(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id).order_by(OrganizationMembership.id).limit(pagination[0]).offset(pagination[1])))

@router.post("/organizations/{organization_id}/memberships", response_model=MembershipOut, status_code=201)
def add_member(organization_id: UUID, body: MembershipCreate, actor=Depends(require_roles("owner", "admin")), db=Depends(get_db)):
    # Owner is established only by bootstrap. Admins cannot create owners or admins.
    own = db.scalar(select(OrganizationMembership).where(OrganizationMembership.organization_id == organization_id, OrganizationMembership.user_id == actor.id))
    if own.role == "admin" and body.role == "admin":
        raise HTTPException(403, "Only owners can appoint administrators")
    member = OrganizationMembership(organization_id=organization_id, **body.model_dump())
    db.add(member); db.flush()
    record_event(db, organization_id, actor, "membership.created", member)
    return member

@router.post("/organizations/{organization_id}/repositories", response_model=RepositoryOut, status_code=201)
def create_repository(organization_id: UUID, body: RepositoryCreate, actor=Depends(require_roles("owner", "admin")), db=Depends(get_db)):
    item = Repository(organization_id=organization_id, **body.model_dump())
    db.add(item); db.flush()
    record_event(db, organization_id, actor, "repository.created", item)
    return item

@router.get("/organizations/{organization_id}/repositories", response_model=list[RepositoryOut])
def repositories(organization_id: UUID, actor=Depends(require_roles(*READ_ROLES)), db=Depends(get_db), pagination=Depends(page)):
    return list(db.scalars(select(Repository).where(Repository.organization_id == organization_id).order_by(Repository.id).limit(pagination[0]).offset(pagination[1])))

@router.get("/organizations/{organization_id}/repositories/{repository_id}", response_model=RepositoryOut)
def repository(organization_id: UUID, repository_id: UUID, actor=Depends(require_roles(*READ_ROLES)), db=Depends(get_db)):
    return scoped_get(db, Repository, organization_id, repository_id)

@router.post("/organizations/{organization_id}/repositories/{repository_id}/archive", response_model=RepositoryOut)
def archive_repository(organization_id: UUID, repository_id: UUID, actor=Depends(require_roles("owner", "admin")), db=Depends(get_db)):
    item = scoped_get(db, Repository, organization_id, repository_id)
    item.status = "archived"
    record_event(db, organization_id, actor, "repository.archived", item)
    db.flush()
    return item

@router.post("/organizations/{organization_id}/scan-jobs", response_model=ScanOut, status_code=201)
def create_scan(organization_id: UUID, body: ScanCreate, actor=Depends(require_roles(*WRITE_ROLES)),
                db=Depends(get_db), registry: Registry = Depends(get_registry)):
    execution = None
    if body.execution is not None:
        existing, execution = simulation_request(db, organization_id, actor.id, body)
        if existing is not None:
            return existing
    repo = lock_scan_repository(db, organization_id, body.repository_id)
    if repo.status != "active":
        raise HTTPException(409, "Repository is archived")
    item = ScanJob(organization_id=organization_id, **body.model_dump(exclude={"model", "execution"}))
    if body.model is not None:
        provenance = bind(repo, body.commit_sha, body.model, registry)
        item.commit_sha = provenance["input"]["commit_sha"]
        item.binding_record = ScanBinding(requester_id=actor.id, provenance=provenance)
    db.add(item)
    db.flush()
    record_event(db, organization_id, actor, "scan.bound" if body.model else "scan.created", item)
    if execution is not None:
        item.execution = execution
        record_event(db, organization_id, actor, "scan.simulation_requested", item)
        db.flush()
    return item

@router.get("/organizations/{organization_id}/scan-jobs", response_model=list[ScanOut])
def scans(organization_id: UUID, actor=Depends(require_roles(*READ_ROLES)), db=Depends(get_db), pagination=Depends(page)):
    return list(db.scalars(select(ScanJob).where(ScanJob.organization_id == organization_id).order_by(ScanJob.id).limit(pagination[0]).offset(pagination[1])))

@router.get("/organizations/{organization_id}/scan-jobs/{scan_id}", response_model=ScanOut)
def scan(organization_id: UUID, scan_id: UUID, actor=Depends(require_roles(*READ_ROLES)), db=Depends(get_db)):
    return scoped_get(db, ScanJob, organization_id, scan_id)

@router.post("/organizations/{organization_id}/scan-jobs/{scan_id}/cancel", response_model=ScanOut)
def cancel_scan(organization_id: UUID, scan_id: UUID, actor=Depends(require_roles(*WRITE_ROLES)), db=Depends(get_db)):
    item = cancel_pending(db, organization_id, scan_id)
    record_event(db, organization_id, actor, "scan.cancelled", item)
    db.flush()
    return item
