"""Allow scan writers to lock one authorized repository without granting updates."""
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    # Keep the migration owner (potentially a superuser) out of the execution path.
    op.execute("""
        DO $owner$
        BEGIN
            IF current_user = 'vulnintel_runtime' OR NOT EXISTS (
                SELECT 1 FROM pg_catalog.pg_class
                WHERE oid = 'public.repositories'::pg_catalog.regclass
                  AND relowner = current_user::pg_catalog.regrole
                  AND relrowsecurity AND NOT relforcerowsecurity
            ) THEN
                RAISE EXCEPTION 'Expected the existing RLS repository owner';
            END IF;
        END;
        $owner$
    """)
    op.execute("""
        CREATE ROLE vulnintel_scan_locker NOLOGIN NOSUPERUSER NOBYPASSRLS
            NOINHERIT NOCREATEDB NOCREATEROLE NOREPLICATION
    """)
    op.execute("GRANT USAGE ON SCHEMA public TO vulnintel_scan_locker")
    op.execute("GRANT EXECUTE ON FUNCTION public.app_actor_id(), public.app_role(uuid) TO vulnintel_scan_locker")
    op.execute("GRANT SELECT (id, status) ON public.organizations TO vulnintel_scan_locker")
    # PostgreSQL requires UPDATE on at least one column for a row lock, even FOR SHARE.
    # The restricted role cannot write a row, including when the actor is an owner.
    op.execute("GRANT SELECT (id, organization_id), UPDATE (id) ON public.repositories TO vulnintel_scan_locker")
    op.execute("""
        CREATE POLICY scan_locker_visibility ON public.repositories
        FOR UPDATE TO vulnintel_scan_locker
        USING (
            organization_id = NULLIF(pg_catalog.current_setting('app.tenant_id', true), '')::uuid
            AND public.app_role(organization_id) IN ('owner', 'admin', 'analyst', 'developer')
        ) WITH CHECK (false)
    """)
    op.execute("""
        CREATE POLICY scan_locker_no_writes ON public.repositories AS RESTRICTIVE
        FOR UPDATE TO vulnintel_scan_locker USING (true) WITH CHECK (false)
    """)
    op.execute("""
        CREATE FUNCTION public.app_lock_scan_repository(target_org uuid, target_repo uuid)
        RETURNS boolean
        LANGUAGE sql VOLATILE SECURITY DEFINER
        SET search_path = pg_catalog, pg_temp
        AS $lock$
            SELECT EXISTS (
                SELECT 1
                FROM public.repositories AS r
                JOIN public.organizations AS o ON o.id = r.organization_id
                WHERE r.organization_id = target_org AND r.id = target_repo
                  AND target_org = NULLIF(pg_catalog.current_setting('app.tenant_id', true), '')::uuid
                  AND o.status = 'active'
                  AND public.app_actor_id() IS NOT NULL
                  AND public.app_role(target_org) IN ('owner', 'admin', 'analyst', 'developer')
                FOR SHARE OF r
            )
        $lock$
    """)
    op.execute("REVOKE ALL ON FUNCTION public.app_lock_scan_repository(uuid, uuid) FROM PUBLIC")
    op.execute("GRANT EXECUTE ON FUNCTION public.app_lock_scan_repository(uuid, uuid) TO vulnintel_runtime")
    op.execute("ALTER FUNCTION public.app_lock_scan_repository(uuid, uuid) OWNER TO vulnintel_scan_locker")


def downgrade():
    op.execute("DROP FUNCTION public.app_lock_scan_repository(uuid, uuid)")
    op.execute("DROP POLICY scan_locker_no_writes ON public.repositories")
    op.execute("DROP POLICY scan_locker_visibility ON public.repositories")
    op.execute("REVOKE SELECT (id, organization_id), UPDATE (id) ON public.repositories FROM vulnintel_scan_locker")
    op.execute("REVOKE SELECT (id, status) ON public.organizations FROM vulnintel_scan_locker")
    op.execute("REVOKE EXECUTE ON FUNCTION public.app_actor_id(), public.app_role(uuid) FROM vulnintel_scan_locker")
    op.execute("REVOKE USAGE ON SCHEMA public FROM vulnintel_scan_locker")
    op.execute("DROP ROLE vulnintel_scan_locker")
