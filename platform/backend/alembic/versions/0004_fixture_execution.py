"""Explicit synthetic execution eligibility and tenant-scoped worker primitives."""
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE public.scan_executions (
            organization_id uuid NOT NULL,
            scan_job_id uuid NOT NULL,
            requester_id uuid NOT NULL REFERENCES public.users(id),
            kind varchar(32) NOT NULL CHECK (kind = 'fixture_simulation'),
            key_sha256 varchar(64) NOT NULL,
            request_sha256 varchar(64) NOT NULL,
            attempt integer NOT NULL DEFAULT 0,
            max_attempts integer NOT NULL DEFAULT 3,
            available_at timestamptz NOT NULL DEFAULT pg_catalog.clock_timestamp(),
            lease_id uuid UNIQUE,
            worker_subject varchar(63),
            claimed_at timestamptz,
            lease_expires_at timestamptz,
            failure_reason varchar(32) CHECK (failure_reason IN ('timeout', 'worker_error', 'lease_expired')),
            PRIMARY KEY (organization_id, scan_job_id),
            FOREIGN KEY (organization_id, scan_job_id) REFERENCES public.scan_jobs(organization_id, id),
            FOREIGN KEY (organization_id, scan_job_id) REFERENCES public.scan_bindings(organization_id, scan_job_id),
            UNIQUE (organization_id, requester_id, key_sha256),
            CHECK (key_sha256 ~ '^[0-9a-f]{64}$' AND request_sha256 ~ '^[0-9a-f]{64}$'),
            CHECK (max_attempts BETWEEN 1 AND 3 AND attempt BETWEEN 0 AND max_attempts),
            CHECK ((attempt = 0 AND lease_id IS NULL AND worker_subject IS NULL
                    AND claimed_at IS NULL AND lease_expires_at IS NULL AND failure_reason IS NULL)
                OR (attempt > 0 AND lease_id IS NOT NULL AND worker_subject IS NOT NULL
                    AND claimed_at IS NOT NULL AND lease_expires_at IS NOT NULL AND lease_expires_at > claimed_at))
        )
    """)
    op.execute("""
        CREATE INDEX ix_scan_executions_queue
        ON public.scan_executions (organization_id, kind, available_at, scan_job_id)
    """)
    op.execute("""
        CREATE TABLE public.fixture_worker_scopes (
            organization_id uuid NOT NULL REFERENCES public.organizations(id),
            worker_subject varchar(63) NOT NULL,
            PRIMARY KEY (organization_id, worker_subject)
        )
    """)
    op.execute("ALTER TABLE public.scan_executions ENABLE ROW LEVEL SECURITY")
    op.execute("""
        CREATE TABLE public.scan_execution_events (
            id uuid PRIMARY KEY DEFAULT pg_catalog.gen_random_uuid(),
            organization_id uuid NOT NULL,
            scan_job_id uuid NOT NULL,
            attempt integer NOT NULL CHECK (attempt BETWEEN 0 AND 3),
            transition varchar(32) NOT NULL
                CHECK (transition IN ('claim','reclaim','retry','complete','fail','expire','retire')),
            worker_subject varchar(63) NOT NULL,
            reason varchar(32) CHECK (reason IN ('timeout','worker_error','lease_expired',
                                                 'organization_inactive','repository_archived')),
            created_at timestamptz NOT NULL DEFAULT pg_catalog.clock_timestamp(),
            FOREIGN KEY (organization_id, scan_job_id)
                REFERENCES public.scan_executions(organization_id, scan_job_id),
            UNIQUE (organization_id, scan_job_id, attempt, transition)
        )
    """)
    op.execute("ALTER TABLE public.scan_execution_events ENABLE ROW LEVEL SECURITY")
    op.execute("REVOKE ALL ON public.scan_execution_events FROM PUBLIC")
    op.execute("ALTER TABLE public.fixture_worker_scopes ENABLE ROW LEVEL SECURITY")
    op.execute("REVOKE ALL ON public.scan_executions, public.fixture_worker_scopes FROM PUBLIC")
    op.execute("GRANT SELECT, INSERT ON public.scan_executions TO vulnintel_runtime")
    op.execute("""
        CREATE POLICY execution_read ON public.scan_executions FOR SELECT TO vulnintel_runtime
        USING (organization_id = NULLIF(pg_catalog.current_setting('app.tenant_id', true), '')::uuid
            AND public.app_role(organization_id) IS NOT NULL)
    """)
    op.execute("""
        CREATE POLICY execution_admit ON public.scan_executions FOR INSERT TO vulnintel_runtime
        WITH CHECK (
            organization_id = NULLIF(pg_catalog.current_setting('app.tenant_id', true), '')::uuid
            AND public.app_role(organization_id) IN ('owner','admin','analyst','developer')
            AND requester_id = public.app_actor_id() AND attempt = 0
            AND EXISTS (
                SELECT 1 FROM public.scan_bindings AS b JOIN public.scan_jobs AS j
                  ON j.organization_id = b.organization_id AND j.id = b.scan_job_id
                WHERE b.organization_id = scan_executions.organization_id
                  AND b.scan_job_id = scan_executions.scan_job_id
                  AND b.requester_id = scan_executions.requester_id
                  AND j.xmin = pg_catalog.pg_current_xact_id()::xid
                  AND b.xmin = pg_catalog.pg_current_xact_id()::xid
                  AND b.provenance->'input'->>'fixture_id' = 'vulnintel-fixture-v1'
                  AND j.status = 'pending' AND j.trigger_type = 'manual'
            )
        )
    """)
    # The human-facing runtime can cancel pending jobs only. It cannot write worker outcomes.
    op.execute("REVOKE UPDATE ON public.scan_jobs FROM vulnintel_runtime")
    op.execute("GRANT UPDATE (status, completed_at) ON public.scan_jobs TO vulnintel_runtime")
    op.execute("""
        CREATE POLICY runtime_cancel_only ON public.scan_jobs AS RESTRICTIVE
        FOR UPDATE TO vulnintel_runtime USING (status = 'pending')
        WITH CHECK (status = 'cancelled' AND completed_at IS NOT NULL)
    """)
    op.execute("CREATE ROLE vulnintel_fixture_worker NOLOGIN NOSUPERUSER NOBYPASSRLS NOINHERIT NOCREATEDB NOCREATEROLE")
    op.execute("CREATE ROLE vulnintel_queue_owner NOLOGIN NOSUPERUSER NOBYPASSRLS NOINHERIT NOCREATEDB NOCREATEROLE")
    op.execute("GRANT USAGE ON SCHEMA public TO vulnintel_fixture_worker, vulnintel_queue_owner")
    # Published scan-job policies reference app_role, even for the restricted definer.
    op.execute("GRANT EXECUTE ON FUNCTION public.app_role(uuid) TO vulnintel_queue_owner")
    op.execute("GRANT SELECT ON public.fixture_worker_scopes TO vulnintel_queue_owner")
    op.execute("""
        GRANT SELECT (organization_id, scan_job_id, kind, attempt, max_attempts, available_at,
                      lease_id, worker_subject, claimed_at, lease_expires_at, failure_reason),
              UPDATE (attempt, available_at, lease_id, worker_subject, claimed_at, lease_expires_at, failure_reason)
        ON public.scan_executions TO vulnintel_queue_owner
    """)
    op.execute("""
        GRANT SELECT (organization_id, id, status, started_at, completed_at),
              UPDATE (status, started_at, completed_at)
        ON public.scan_jobs TO vulnintel_queue_owner
    """)
    op.execute("""
        CREATE POLICY worker_scope ON public.fixture_worker_scopes FOR SELECT TO vulnintel_queue_owner
        USING (worker_subject = session_user)
    """)
    op.execute("""
        CREATE POLICY queue_scope ON public.scan_executions TO vulnintel_queue_owner
        USING (kind = 'fixture_simulation' AND EXISTS (
            SELECT 1 FROM public.fixture_worker_scopes AS s
            WHERE s.organization_id = scan_executions.organization_id AND s.worker_subject = session_user
        ))
    """)
    op.execute("""
        CREATE POLICY queue_job_scope ON public.scan_jobs TO vulnintel_queue_owner
        USING (EXISTS (
            SELECT 1 FROM public.scan_executions AS e
            WHERE e.organization_id = scan_jobs.organization_id AND e.scan_job_id = scan_jobs.id
              AND e.kind = 'fixture_simulation'
        ))
    """)
    op.execute("""
        CREATE POLICY queue_job_guard ON public.scan_jobs AS RESTRICTIVE FOR UPDATE TO vulnintel_queue_owner
        USING (status IN ('pending', 'running'))
        WITH CHECK (status IN ('pending','running','completed','failed','cancelled'))
    """)
    op.execute("""
        GRANT INSERT (organization_id, scan_job_id, attempt, transition, worker_subject, reason)
        ON public.scan_execution_events TO vulnintel_queue_owner
    """)
    op.execute("""
        CREATE POLICY execution_event_append ON public.scan_execution_events
        FOR INSERT TO vulnintel_queue_owner WITH CHECK (
            worker_subject = session_user AND EXISTS (
                SELECT 1 FROM public.scan_executions AS e
                WHERE e.organization_id = scan_execution_events.organization_id
                  AND e.scan_job_id = scan_execution_events.scan_job_id
                  AND e.attempt = scan_execution_events.attempt
            )
        )
    """)
    # Row locks require UPDATE on one column. Restrictive policies deny actual writes.
    op.execute("GRANT SELECT (id, status), UPDATE (id) ON public.organizations TO vulnintel_queue_owner")
    op.execute("GRANT SELECT (id, organization_id, status), UPDATE (id) ON public.repositories TO vulnintel_queue_owner")
    op.execute("GRANT SELECT (repository_id) ON public.scan_jobs TO vulnintel_queue_owner")
    for table, tenant in (("organizations", "id"), ("repositories", "organization_id")):
        op.execute(f"""
            CREATE POLICY queue_source_scope ON public.{table} TO vulnintel_queue_owner
            USING (EXISTS (
                SELECT 1 FROM public.fixture_worker_scopes AS s
                WHERE s.organization_id = {table}.{tenant} AND s.worker_subject = session_user
            )) WITH CHECK (false)
        """)
        op.execute(f"""
            CREATE POLICY queue_source_no_writes ON public.{table} AS RESTRICTIVE
            FOR UPDATE TO vulnintel_queue_owner USING (true) WITH CHECK (false)
        """)
    op.execute(CLAIM)
    op.execute(TRANSITION)
    op.execute(RECOVER)
    for signature in FUNCTIONS:
        op.execute(f"REVOKE ALL ON FUNCTION {signature} FROM PUBLIC")
        op.execute(f"GRANT EXECUTE ON FUNCTION {signature} TO vulnintel_fixture_worker")
        op.execute(f"ALTER FUNCTION {signature} OWNER TO vulnintel_queue_owner")


FUNCTIONS = (
    "public.app_claim_fixture(uuid, integer)",
    "public.app_transition_fixture(uuid, uuid, uuid, text, integer, text)",
    "public.app_recover_fixture(uuid, boolean)",
)


def downgrade():
    # Export execution metadata and scope assignments before operational rollback.
    for signature in FUNCTIONS:
        op.execute(f"DROP FUNCTION {signature}")
    op.execute("DROP POLICY queue_job_guard ON public.scan_jobs")
    for table in ("organizations", "repositories"):
        op.execute(f"DROP POLICY queue_source_no_writes ON public.{table}")
        op.execute(f"DROP POLICY queue_source_scope ON public.{table}")
    op.execute("REVOKE SELECT (id, status), UPDATE (id) ON public.organizations FROM vulnintel_queue_owner")
    op.execute("REVOKE SELECT (id, organization_id, status), UPDATE (id) ON public.repositories FROM vulnintel_queue_owner")
    op.execute("REVOKE SELECT (repository_id) ON public.scan_jobs FROM vulnintel_queue_owner")
    op.execute("DROP POLICY queue_job_scope ON public.scan_jobs")
    op.execute("DROP POLICY runtime_cancel_only ON public.scan_jobs")
    op.execute("REVOKE UPDATE (status, completed_at) ON public.scan_jobs FROM vulnintel_runtime")
    op.execute("GRANT UPDATE ON public.scan_jobs TO vulnintel_runtime")
    op.execute("REVOKE SELECT (organization_id, id, status, started_at, completed_at), UPDATE (status, started_at, completed_at) ON public.scan_jobs FROM vulnintel_queue_owner")
    op.execute("DROP TABLE public.scan_execution_events")
    op.execute("DROP TABLE public.scan_executions")
    op.execute("DROP TABLE public.fixture_worker_scopes")
    op.execute("REVOKE EXECUTE ON FUNCTION public.app_role(uuid) FROM vulnintel_queue_owner")
    op.execute("REVOKE USAGE ON SCHEMA public FROM vulnintel_fixture_worker, vulnintel_queue_owner")
    op.execute("DROP ROLE vulnintel_queue_owner")
    op.execute("DROP ROLE vulnintel_fixture_worker")


# The session login, never a supplied worker name or application tenant GUC,
# identifies the worker. The scope table is visible to this owner only for that login.
AUTHORIZATION = """
    IF NOT pg_catalog.pg_has_role(session_user, 'vulnintel_fixture_worker', 'MEMBER')
       OR NOT EXISTS (
           SELECT 1 FROM public.fixture_worker_scopes AS s
           WHERE s.organization_id = target_org AND s.worker_subject = session_user
       ) THEN
        RAISE EXCEPTION 'Fixture worker access denied' USING ERRCODE = '42501';
    END IF;
"""

CLAIM = """
    CREATE FUNCTION public.app_claim_fixture(target_org uuid, seconds integer)
    RETURNS TABLE (organization_id uuid, job_id uuid, worker_subject text,
                   lease_id uuid, lease_expires_at timestamptz, attempt integer)
    LANGUAGE plpgsql VOLATILE SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp
    AS $claim$
    DECLARE
        selected_job uuid;
        next_attempt integer;
        reclaimed boolean;
        stamp timestamptz;
    BEGIN
""" + AUTHORIZATION + """
        IF seconds IS NULL OR seconds NOT BETWEEN 1 AND 300 THEN
            RAISE EXCEPTION 'Invalid lease duration' USING ERRCODE = '22023';
        END IF;
        SELECT j.id, e.attempt + 1, j.status = 'running' INTO selected_job, next_attempt, reclaimed
        FROM public.scan_jobs AS j JOIN public.scan_executions AS e
          ON e.organization_id = j.organization_id AND e.scan_job_id = j.id
        JOIN public.organizations AS o ON o.id = j.organization_id
        JOIN public.repositories AS r ON r.organization_id = j.organization_id AND r.id = j.repository_id
        WHERE j.organization_id = target_org AND e.kind = 'fixture_simulation'
          AND o.status = 'active' AND r.status = 'active'
          AND e.attempt < e.max_attempts
          AND ((j.status = 'pending' AND e.available_at <= pg_catalog.clock_timestamp())
            OR (j.status = 'running' AND e.lease_expires_at <= pg_catalog.clock_timestamp()))
        ORDER BY e.available_at, e.scan_job_id
        LIMIT 1 FOR UPDATE OF j, e SKIP LOCKED FOR SHARE OF o, r SKIP LOCKED;
        IF NOT FOUND THEN RETURN; END IF;

        stamp := pg_catalog.clock_timestamp();
        UPDATE public.scan_jobs AS j
        SET status = 'running', started_at = COALESCE(j.started_at, stamp)
        WHERE j.organization_id = target_org AND j.id = selected_job;
        IF NOT FOUND THEN RAISE EXCEPTION 'Job transition denied'; END IF;
        RETURN QUERY
        UPDATE public.scan_executions AS e
        SET attempt = e.attempt + 1, worker_subject = session_user,
            lease_id = pg_catalog.gen_random_uuid(), claimed_at = stamp,
            lease_expires_at = stamp + pg_catalog.make_interval(secs => seconds),
            failure_reason = NULL
        WHERE e.organization_id = target_org AND e.scan_job_id = selected_job
        RETURNING e.organization_id, e.scan_job_id, e.worker_subject::text,
                  e.lease_id, e.lease_expires_at, e.attempt;
        IF NOT FOUND THEN RAISE EXCEPTION 'Execution transition denied'; END IF;
        INSERT INTO public.scan_execution_events
            (organization_id, scan_job_id, attempt, transition, worker_subject, reason)
        VALUES (target_org, selected_job, next_attempt, CASE WHEN reclaimed THEN 'reclaim' ELSE 'claim' END,
                session_user, CASE WHEN reclaimed THEN 'lease_expired' END);
    END;
    $claim$
"""

TRANSITION = """
    CREATE FUNCTION public.app_transition_fixture(
        target_org uuid, target_job uuid, expected_lease uuid,
        operation text, seconds integer, reason text
    ) RETURNS timestamptz
    LANGUAGE plpgsql VOLATILE SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp
    AS $transition$
    DECLARE
        stamp timestamptz;
        expiry timestamptz;
        current_attempt integer;
        max_attempts integer;
        source_active boolean;
    BEGIN
""" + AUTHORIZATION + """
        IF operation IS NULL OR operation NOT IN ('renew', 'retry', 'complete', 'fail', 'expire')
          OR seconds IS NULL OR seconds NOT BETWEEN 0 AND 300
          OR (operation = 'renew' AND seconds = 0)
          OR (operation NOT IN ('renew', 'retry') AND seconds <> 0)
          OR (operation IN ('retry', 'fail') AND (reason IS NULL OR reason NOT IN ('timeout', 'worker_error')))
          OR (operation NOT IN ('retry', 'fail') AND reason IS NOT NULL) THEN
            RAISE EXCEPTION 'Invalid fixture transition' USING ERRCODE = '22023';
        END IF;
        SELECT e.lease_expires_at, e.attempt, e.max_attempts, o.status = 'active' AND r.status = 'active'
        INTO expiry, current_attempt, max_attempts, source_active
        FROM public.scan_jobs AS j JOIN public.scan_executions AS e
          ON e.organization_id = j.organization_id AND e.scan_job_id = j.id
        JOIN public.organizations AS o ON o.id = j.organization_id
        JOIN public.repositories AS r ON r.organization_id = j.organization_id AND r.id = j.repository_id
        WHERE j.organization_id = target_org AND j.id = target_job AND j.status = 'running'
          AND e.kind = 'fixture_simulation' AND e.lease_id = expected_lease
          AND (operation = 'expire' OR e.worker_subject = session_user)
        FOR UPDATE OF j, e FOR SHARE OF o, r;
        IF NOT FOUND THEN RETURN NULL; END IF;
        stamp := pg_catalog.clock_timestamp();
        IF NOT source_active AND operation IN ('renew','retry','complete') THEN RETURN NULL; END IF;
        -- Expiry recovery can only close the exact, exhausted attempt as failed.
        IF operation = 'expire' THEN
            IF expiry > stamp OR current_attempt < max_attempts THEN RETURN NULL; END IF;
        ELSIF expiry <= stamp OR (operation = 'retry' AND current_attempt >= max_attempts) THEN
            RETURN NULL;
        END IF;
        IF operation = 'renew' THEN
            UPDATE public.scan_executions AS e
            SET lease_expires_at = GREATEST(expiry, stamp + pg_catalog.make_interval(secs => seconds))
            WHERE e.organization_id = target_org AND e.scan_job_id = target_job
            RETURNING e.lease_expires_at INTO expiry;
            IF NOT FOUND THEN RAISE EXCEPTION 'Lease renewal denied'; END IF;
            RETURN expiry;
        END IF;
        UPDATE public.scan_executions AS e
        SET failure_reason = CASE WHEN operation = 'expire' THEN 'lease_expired' ELSE reason END,
            available_at = CASE WHEN operation = 'retry' THEN stamp + pg_catalog.make_interval(secs => seconds)
                                ELSE e.available_at END
        WHERE e.organization_id = target_org AND e.scan_job_id = target_job;
        IF NOT FOUND THEN RAISE EXCEPTION 'Execution transition denied'; END IF;
        UPDATE public.scan_jobs AS j
        SET status = CASE operation WHEN 'retry' THEN 'pending' WHEN 'complete' THEN 'completed' ELSE 'failed' END,
            completed_at = CASE WHEN operation = 'retry' THEN NULL ELSE stamp END
        WHERE j.organization_id = target_org AND j.id = target_job AND j.status = 'running';
        IF NOT FOUND THEN RAISE EXCEPTION 'Job transition denied'; END IF;
        INSERT INTO public.scan_execution_events
            (organization_id, scan_job_id, attempt, transition, worker_subject, reason)
        VALUES (target_org, target_job, current_attempt, operation, session_user,
                CASE WHEN operation = 'expire' THEN 'lease_expired' ELSE reason END);
        RETURN stamp;
    END;
    $transition$
"""


RECOVER = """
    CREATE FUNCTION public.app_recover_fixture(target_org uuid, ineligible boolean)
    RETURNS boolean
    LANGUAGE plpgsql VOLATILE SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp
    AS $recover$
    DECLARE
        selected_job uuid;
        selected_lease uuid;
        selected_attempt integer;
        prior_status text;
        cause text;
    BEGIN
""" + AUTHORIZATION + """
        IF ineligible IS NULL THEN RAISE EXCEPTION 'Recovery mode required'; END IF;
        SELECT j.id, e.lease_id, e.attempt, j.status,
               CASE WHEN o.status <> 'active' THEN 'organization_inactive' ELSE 'repository_archived' END
        INTO selected_job, selected_lease, selected_attempt, prior_status, cause
        FROM public.scan_jobs AS j JOIN public.scan_executions AS e
          ON e.organization_id = j.organization_id AND e.scan_job_id = j.id
        JOIN public.organizations AS o ON o.id = j.organization_id
        JOIN public.repositories AS r ON r.organization_id = j.organization_id AND r.id = j.repository_id
        WHERE j.organization_id = target_org AND e.kind = 'fixture_simulation'
          AND ((j.status = 'running' AND e.lease_expires_at <= pg_catalog.clock_timestamp())
               OR (ineligible AND j.status = 'pending'))
          AND (CASE WHEN ineligible THEN o.status <> 'active' OR r.status <> 'active'
                    ELSE e.attempt = e.max_attempts END)
        ORDER BY e.available_at, j.id
        LIMIT 1 FOR UPDATE OF j, e SKIP LOCKED FOR SHARE OF o, r SKIP LOCKED;
        IF NOT FOUND THEN RETURN false; END IF;
        IF NOT ineligible THEN
            RETURN public.app_transition_fixture(target_org, selected_job, selected_lease, 'expire', 0, NULL)
                   IS NOT NULL;
        END IF;
        IF prior_status = 'running' THEN
            UPDATE public.scan_executions SET failure_reason = 'lease_expired'
            WHERE organization_id = target_org AND scan_job_id = selected_job
              AND lease_id = selected_lease AND lease_expires_at <= pg_catalog.clock_timestamp();
            IF NOT FOUND THEN RETURN false; END IF;
        END IF;
        UPDATE public.scan_jobs
        SET status = CASE WHEN prior_status = 'pending' THEN 'cancelled' ELSE 'failed' END,
            completed_at = pg_catalog.clock_timestamp()
        WHERE organization_id = target_org AND id = selected_job AND status = prior_status;
        IF NOT FOUND THEN RAISE EXCEPTION 'Retirement denied'; END IF;
        INSERT INTO public.scan_execution_events
            (organization_id, scan_job_id, attempt, transition, worker_subject, reason)
        VALUES (target_org, selected_job, selected_attempt, 'retire', session_user, cause);
        RETURN true;
    END;
    $recover$
"""
