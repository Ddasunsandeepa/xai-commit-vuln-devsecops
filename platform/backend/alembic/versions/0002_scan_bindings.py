"""Add append-only tenant-scoped scan binding provenance."""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE scan_bindings (
            organization_id uuid NOT NULL,
            scan_job_id uuid NOT NULL,
            requester_id uuid NOT NULL REFERENCES users(id),
            provenance jsonb NOT NULL CHECK (octet_length(provenance::text) <= 16384),
            PRIMARY KEY (organization_id, scan_job_id),
            FOREIGN KEY (organization_id, scan_job_id) REFERENCES scan_jobs(organization_id, id)
        )
    """)
    op.execute("ALTER TABLE scan_bindings ENABLE ROW LEVEL SECURITY")
    op.execute("""
        CREATE POLICY tenant_read ON scan_bindings FOR SELECT USING (
            organization_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
            AND app_role(organization_id) IS NOT NULL
        )
    """)
    op.execute("""
        CREATE POLICY tenant_insert ON scan_bindings FOR INSERT WITH CHECK (
            organization_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
            AND app_role(organization_id) IN ('owner','admin','analyst','developer')
            AND requester_id = app_actor_id()
            AND EXISTS (
                SELECT 1 FROM scan_jobs job
                WHERE job.organization_id = scan_bindings.organization_id
                AND job.id = scan_bindings.scan_job_id AND job.status = 'pending'
                AND job.repository_id::text = provenance->'input'->>'repository_id'
                AND job.commit_sha = provenance->'input'->>'commit_sha'
                AND job.organization_id::text = provenance->'input'->>'organization_id'
            )
        )
    """)
    op.execute("GRANT SELECT, INSERT ON scan_bindings TO vulnintel_runtime")


def downgrade():
    op.execute("DROP TABLE scan_bindings")
