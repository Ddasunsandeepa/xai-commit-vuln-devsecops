"""Frozen initial PostgreSQL schema, policies and bootstrap functions."""
from alembic import op
revision = "0001"
down_revision = None
branch_labels = None
depends_on = None
STATEMENTS = [
    r"""
CREATE TABLE organizations (
	name VARCHAR(200) NOT NULL, 
	slug VARCHAR(80) NOT NULL, 
	status VARCHAR(20) NOT NULL, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	CHECK (status IN ('active','suspended')), 
	UNIQUE (slug)
)

""",
    r"""
CREATE TABLE users (
	email VARCHAR(320) NOT NULL, 
	display_name VARCHAR(200) NOT NULL, 
	issuer VARCHAR(500) NOT NULL, 
	subject VARCHAR(255) NOT NULL, 
	active BOOLEAN NOT NULL, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (issuer, subject)
)

""",
    r"""
CREATE TABLE audit_events (
	organization_id UUID NOT NULL, 
	actor_id UUID NOT NULL, 
	action VARCHAR(80) NOT NULL, 
	resource_type VARCHAR(80) NOT NULL, 
	resource_id UUID NOT NULL, 
	sanitized_metadata JSONB NOT NULL, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(organization_id) REFERENCES organizations (id), 
	FOREIGN KEY(actor_id) REFERENCES users (id)
)

""",
    r"""CREATE INDEX ix_audit_events_organization_id ON audit_events (organization_id)""",
    r"""
CREATE TABLE organization_memberships (
	organization_id UUID NOT NULL, 
	user_id UUID NOT NULL, 
	role VARCHAR(20) NOT NULL, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (organization_id, user_id), 
	CHECK (role IN ('owner','admin','analyst','developer','viewer')), 
	FOREIGN KEY(organization_id) REFERENCES organizations (id), 
	FOREIGN KEY(user_id) REFERENCES users (id)
)

""",
    r"""CREATE INDEX ix_organization_memberships_user_id ON organization_memberships (user_id)""",
    r"""CREATE INDEX ix_organization_memberships_organization_id ON organization_memberships (organization_id)""",
    r"""
CREATE TABLE repositories (
	organization_id UUID NOT NULL, 
	name VARCHAR(200) NOT NULL, 
	provider VARCHAR(30) NOT NULL, 
	external_id VARCHAR(255) NOT NULL, 
	url VARCHAR(1000) NOT NULL, 
	default_branch VARCHAR(255) NOT NULL, 
	preferred_language VARCHAR(40), 
	status VARCHAR(20) NOT NULL, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (organization_id, id), 
	UNIQUE (organization_id, provider, external_id), 
	CHECK (status IN ('active','archived')), 
	FOREIGN KEY(organization_id) REFERENCES organizations (id)
)

""",
    r"""CREATE INDEX ix_repositories_organization_id ON repositories (organization_id)""",
    r"""
CREATE TABLE scan_jobs (
	organization_id UUID NOT NULL, 
	repository_id UUID NOT NULL, 
	commit_sha VARCHAR(64) NOT NULL, 
	trigger_type VARCHAR(20) NOT NULL, 
	status VARCHAR(20) NOT NULL, 
	started_at TIMESTAMP WITH TIME ZONE, 
	completed_at TIMESTAMP WITH TIME ZONE, 
	error_details JSONB, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (organization_id, id), 
	FOREIGN KEY(organization_id, repository_id) REFERENCES repositories (organization_id, id), 
	CHECK (status IN ('pending','running','completed','failed','cancelled')), 
	CHECK (trigger_type IN ('manual','ci','webhook')), 
	CHECK ((status IN ('pending','cancelled') OR started_at IS NOT NULL) AND (status NOT IN ('completed','failed','cancelled') OR completed_at IS NOT NULL)), 
	FOREIGN KEY(organization_id) REFERENCES organizations (id)
)

""",
    r"""CREATE INDEX ix_scan_jobs_org_status ON scan_jobs (organization_id, status)""",
    r"""CREATE INDEX ix_scan_jobs_organization_id ON scan_jobs (organization_id)""",
    r"""
CREATE TABLE findings (
	organization_id UUID NOT NULL, 
	scan_job_id UUID NOT NULL, 
	evidence_type VARCHAR(30) NOT NULL, 
	model_identifier VARCHAR(200), 
	model_version VARCHAR(100), 
	prediction_score FLOAT, 
	severity VARCHAR(20), 
	explanation_metadata JSONB NOT NULL, 
	id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(organization_id, scan_job_id) REFERENCES scan_jobs (organization_id, id), 
	CHECK (evidence_type IN ('function_model','commit_model','static_analysis','manual')), 
	CHECK (prediction_score IS NULL OR (prediction_score >= 0 AND prediction_score <= 1)), 
	FOREIGN KEY(organization_id) REFERENCES organizations (id)
)

""",
    r"""CREATE INDEX ix_findings_organization_id ON findings (organization_id)""",
    r"""
CREATE FUNCTION app_actor_id() RETURNS uuid LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public AS $$
 SELECT id FROM public.users WHERE issuer=current_setting('app.issuer',true) AND subject=current_setting('app.subject',true) AND active
$$;
CREATE FUNCTION app_role(org uuid) RETURNS text LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public AS $$
 SELECT role FROM public.organization_memberships WHERE organization_id=org AND user_id=public.app_actor_id()
$$;
CREATE FUNCTION app_bootstrap_organization(org_name text, org_slug text) RETURNS uuid LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public AS $$
DECLARE actor uuid; org uuid;
BEGIN
 actor := public.app_actor_id();
 IF actor IS NULL THEN RAISE EXCEPTION 'Active identity required' USING ERRCODE='42501'; END IF;
 org := gen_random_uuid();
 INSERT INTO public.organizations(id,name,slug,status) VALUES(org,org_name,org_slug,'active');
 INSERT INTO public.organization_memberships(id,organization_id,user_id,role) VALUES(gen_random_uuid(),org,actor,'owner');
 RETURN org;
END $$;
REVOKE ALL ON FUNCTION app_actor_id(), app_role(uuid), app_bootstrap_organization(text,text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION app_actor_id(), app_role(uuid), app_bootstrap_organization(text,text) TO vulnintel_runtime;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO vulnintel_runtime;
GRANT SELECT,INSERT,UPDATE ON users TO vulnintel_runtime;
GRANT SELECT ON organizations TO vulnintel_runtime;
GRANT SELECT,INSERT ON organization_memberships TO vulnintel_runtime;
GRANT SELECT,INSERT,UPDATE ON repositories,scan_jobs TO vulnintel_runtime;
GRANT SELECT,INSERT ON findings,audit_events TO vulnintel_runtime;
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
CREATE POLICY self_user ON users USING (issuer=current_setting('app.issuer',true) AND subject=current_setting('app.subject',true)) WITH CHECK (issuer=current_setting('app.issuer',true) AND subject=current_setting('app.subject',true) AND active);
ALTER TABLE organizations ENABLE ROW LEVEL SECURITY;
CREATE POLICY member_org ON organizations FOR SELECT USING (app_role(id) IS NOT NULL);
ALTER TABLE organization_memberships ENABLE ROW LEVEL SECURITY;
CREATE POLICY membership_read ON organization_memberships FOR SELECT USING (user_id=app_actor_id() OR (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin')));
CREATE POLICY membership_insert ON organization_memberships FOR INSERT WITH CHECK (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND (app_role(organization_id)='owner' AND role <> 'owner' OR app_role(organization_id)='admin' AND role IN ('analyst','developer','viewer')));
ALTER TABLE repositories ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_read ON repositories FOR SELECT USING (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IS NOT NULL);
CREATE POLICY tenant_insert ON repositories FOR INSERT WITH CHECK (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin'));
CREATE POLICY tenant_update ON repositories FOR UPDATE USING (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin')) WITH CHECK (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin'));
ALTER TABLE scan_jobs ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_read ON scan_jobs FOR SELECT USING (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IS NOT NULL);
CREATE POLICY tenant_insert ON scan_jobs FOR INSERT WITH CHECK (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin','analyst','developer'));
CREATE POLICY tenant_update ON scan_jobs FOR UPDATE USING (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin','analyst','developer')) WITH CHECK (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IN ('owner','admin','analyst','developer'));
ALTER TABLE findings ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_read ON findings FOR SELECT USING (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IS NOT NULL);
ALTER TABLE audit_events ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_read ON audit_events FOR SELECT USING (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IS NOT NULL);
CREATE POLICY tenant_insert ON audit_events FOR INSERT WITH CHECK (organization_id=NULLIF(current_setting('app.tenant_id',true),'')::uuid AND app_role(organization_id) IS NOT NULL AND actor_id=app_actor_id());
""",
]

def upgrade():
    for statement in STATEMENTS:
        op.execute(statement)
    op.execute("GRANT SELECT ON alembic_version TO vulnintel_runtime")

def downgrade():
    op.execute("DROP FUNCTION app_bootstrap_organization(text,text)")
    for table in ["audit_events", "findings", "scan_jobs", "repositories", "organization_memberships", "organizations", "users"]:
        op.execute("DROP TABLE " + table + " CASCADE")
    op.execute("DROP FUNCTION app_role(uuid)")
    op.execute("DROP FUNCTION app_actor_id()")
