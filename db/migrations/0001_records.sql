-- The store of record: who owns a trip, what was approved and by whom, and the audit trail.
-- Run by db.py as travelagent_owner. The service connects as travelagent_app, which owns nothing.
--
-- What this file makes the DATABASE enforce, whatever SQL the application sends:
--   tenancy       a row is seen and written only by a transaction whose app.tenant_id is its tenant
--   approvals     status moves only the allowed ways; what was approved never changes; a decision
--                 is written once, names this approval and one of its approvers, and agrees with
--                 the status; every status change leaves a row in approval_transition
--   the trail     audit events, reports and transitions can be added, never changed or removed
--   trips         an approval, an event and a report each belong to a trip that is on record
-- It holds against travelagent_app. The owner and the database's master user can change anything.
--
-- What it does NOT enforce, and the service (records.py) does: that an answer came in time, that
-- the person recorded as deciding is who a verified token said (app.actor_id and the decision's
-- approver are what the service says they are), and that audit positions have no gaps.

-- ------------------------------------------------------------------ trip
CREATE TABLE records.trip (
    tenant_id     text        NOT NULL CHECK (tenant_id <> ''),
    trip_id       text        NOT NULL CHECK (trip_id <> ''),
    owner_id      text        NOT NULL CHECK (owner_id <> ''),   -- the traveler: only they send it messages
    participants  text[]      NOT NULL,                          -- the owner and who could approve their trip
    created_at    timestamptz NOT NULL,
    schema_version integer    NOT NULL,
    PRIMARY KEY (tenant_id, trip_id),
    -- The trip's id is also its thread's id, and thread state has no tenant: no two trips share one.
    UNIQUE (trip_id),
    CHECK (owner_id = ANY (participants))
);
CREATE INDEX trip_participants ON records.trip USING gin (participants);

-- ------------------------------------------------------------------ approval
CREATE TABLE records.approval (
    tenant_id         text        NOT NULL CHECK (tenant_id <> ''),
    snapshot_id       text        NOT NULL CHECK (snapshot_id <> ''),
    trip_id           text        NOT NULL,
    request_id        text        NOT NULL,
    status            text        NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'expired', 'cancelled', 'consumed')),
    -- What the rules and the screens need, beside the evidence they were taken from.
    offer_fingerprint text        NOT NULL,
    traveler_id       text        NOT NULL,
    approver_ids      text[]      NOT NULL CHECK (cardinality(approver_ids) > 0),
    respond_by        timestamptz NOT NULL,
    window_closes_at  timestamptz NOT NULL,
    -- The evidence, as the models were: what was approved (snapshot), who was asked and by when
    -- (request, as it was opened), the flights themselves (offer), and the answer (decision).
    snapshot          jsonb       NOT NULL,
    request           jsonb       NOT NULL,
    offer             jsonb       NOT NULL,
    decision          jsonb,
    schema_version    integer     NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now(),
    updated_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, snapshot_id),
    UNIQUE (tenant_id, request_id),
    FOREIGN KEY (tenant_id, trip_id) REFERENCES records.trip (tenant_id, trip_id),
    CONSTRAINT traveler_is_not_an_approver CHECK (NOT (traveler_id = ANY (approver_ids))),
    -- A decision, when there is one, is a yes or a no about THIS approval by one of ITS approvers.
    -- Each test is written so that a missing or wrongly typed value fails it (a comparison with
    -- NULL is neither true nor false, and a CHECK lets "not false" through).
    CONSTRAINT decision_is_about_this_approval CHECK (
        decision IS NULL
        OR (
            jsonb_typeof(decision) = 'object'
            AND jsonb_typeof(decision -> 'approved') = 'boolean'
            AND (decision ->> 'tenant_id') IS NOT DISTINCT FROM tenant_id
            AND (decision ->> 'snapshot_id') IS NOT DISTINCT FROM snapshot_id
            AND (decision ->> 'offer_fingerprint') IS NOT DISTINCT FROM offer_fingerprint
            AND coalesce((decision ->> 'approver_id') = ANY (approver_ids), false)
        )
    ),
    -- A decision exists when the approval was ever decided, and agrees with the status while the
    -- status is the decision's own.
    CONSTRAINT decided_has_a_decision CHECK (status NOT IN ('approved', 'rejected', 'consumed') OR decision IS NOT NULL),
    CONSTRAINT approved_was_approved CHECK (status NOT IN ('approved', 'consumed') OR (decision -> 'approved') IS NOT DISTINCT FROM 'true'::jsonb),
    CONSTRAINT rejected_was_rejected CHECK (status <> 'rejected' OR (decision -> 'approved') IS NOT DISTINCT FROM 'false'::jsonb)
);
CREATE INDEX approval_by_trip ON records.approval (tenant_id, trip_id);
CREATE INDEX approval_pending_for ON records.approval USING gin (approver_ids) WHERE status = 'pending';

CREATE TABLE records.approval_transition (
    tenant_id    text        NOT NULL CHECK (tenant_id <> ''),
    snapshot_id  text        NOT NULL,
    ordinal      integer     NOT NULL CHECK (ordinal >= 1),
    from_status  text,                                  -- NULL for the row that opened the approval
    to_status    text        NOT NULL,
    actor_id     text        NOT NULL,                  -- who caused it, as the service knew them
    at           timestamptz NOT NULL DEFAULT now(),    -- the database's clock, not a caller's
    decision     jsonb,                                 -- the answer, on the move that recorded it
    PRIMARY KEY (tenant_id, snapshot_id, ordinal)
);

-- The allowed moves. domain_models.APPROVAL_TRANSITIONS says the same; a test holds them together.
CREATE FUNCTION records.approval_move_allowed(from_status text, to_status text) RETURNS boolean
LANGUAGE sql IMMUTABLE AS $$
    SELECT (from_status, to_status) IN (
        ('pending', 'approved'), ('pending', 'rejected'), ('pending', 'expired'), ('pending', 'cancelled'),
        ('approved', 'expired'), ('approved', 'cancelled'), ('approved', 'consumed')
    )
$$;

CREATE FUNCTION records.approval_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'pending' OR NEW.decision IS NOT NULL THEN
            RAISE EXCEPTION 'an approval is opened pending, with no decision' USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;

    -- What was asked and what was approved never change.
    IF (NEW.tenant_id, NEW.snapshot_id, NEW.trip_id, NEW.request_id, NEW.offer_fingerprint, NEW.traveler_id,
        NEW.approver_ids, NEW.respond_by, NEW.window_closes_at, NEW.snapshot, NEW.request, NEW.offer,
        NEW.schema_version, NEW.created_at)
       IS DISTINCT FROM
       (OLD.tenant_id, OLD.snapshot_id, OLD.trip_id, OLD.request_id, OLD.offer_fingerprint, OLD.traveler_id,
        OLD.approver_ids, OLD.respond_by, OLD.window_closes_at, OLD.snapshot, OLD.request, OLD.offer,
        OLD.schema_version, OLD.created_at) THEN
        RAISE EXCEPTION 'only the status and the decision of an approval can change' USING ERRCODE = 'check_violation';
    END IF;
    IF NOT records.approval_move_allowed(OLD.status, NEW.status) THEN
        RAISE EXCEPTION 'an approval cannot go from % to %', OLD.status, NEW.status USING ERRCODE = 'check_violation';
    END IF;
    -- A decision is written by the move that decides, and never again.
    IF OLD.status = 'pending' AND NEW.status IN ('approved', 'rejected') THEN
        IF NEW.decision IS NULL THEN
            RAISE EXCEPTION 'a decided approval needs its decision' USING ERRCODE = 'check_violation';
        END IF;
    ELSIF NEW.decision IS DISTINCT FROM OLD.decision THEN
        RAISE EXCEPTION 'a decision is written once, by the move that decides' USING ERRCODE = 'check_violation';
    END IF;
    NEW.updated_at := now();
    RETURN NEW;
END
$$;
CREATE TRIGGER approval_guard BEFORE INSERT OR UPDATE ON records.approval
    FOR EACH ROW EXECUTE FUNCTION records.approval_guard();

-- Every status change leaves a row. The application cannot write approval_transition itself, so
-- this function runs as its owner; the row it writes still has to pass the tenant policy.
CREATE FUNCTION records.approval_log() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    actor text := nullif(current_setting('app.actor_id', true), '');
BEGIN
    IF actor IS NULL THEN
        RAISE EXCEPTION 'app.actor_id must say who is changing an approval' USING ERRCODE = 'check_violation';
    END IF;
    INSERT INTO records.approval_transition (tenant_id, snapshot_id, ordinal, from_status, to_status, actor_id, decision)
    SELECT NEW.tenant_id, NEW.snapshot_id,
           coalesce(max(t.ordinal), 0) + 1,   -- the approval's row is locked by this statement, so no two moves interleave
           CASE WHEN TG_OP = 'UPDATE' THEN OLD.status END,
           NEW.status, actor,
           CASE WHEN TG_OP = 'UPDATE' AND NEW.decision IS DISTINCT FROM OLD.decision THEN NEW.decision END
      FROM records.approval_transition t
     WHERE t.tenant_id = NEW.tenant_id AND t.snapshot_id = NEW.snapshot_id;
    RETURN NULL;
END
$$;
CREATE TRIGGER approval_log AFTER INSERT OR UPDATE ON records.approval
    FOR EACH ROW EXECUTE FUNCTION records.approval_log();

-- ------------------------------------------------------------------ the audit trail
CREATE TABLE records.audit_event (
    tenant_id      text        NOT NULL CHECK (tenant_id <> ''),
    trip_id        text        NOT NULL,
    position       integer     NOT NULL CHECK (position >= 0),  -- its place in the trip's own list: the order
    event_id       text        NOT NULL,
    event_type     text        NOT NULL,
    occurred_at    timestamptz NOT NULL,
    payload        jsonb       NOT NULL,                        -- the AuditEvent, whole
    schema_version integer     NOT NULL,
    recorded_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, trip_id, position),
    UNIQUE (tenant_id, event_id),
    FOREIGN KEY (tenant_id, trip_id) REFERENCES records.trip (tenant_id, trip_id)
);

CREATE TABLE records.verification_report (
    tenant_id      text        NOT NULL CHECK (tenant_id <> ''),
    report_id      text        NOT NULL,
    trip_id        text        NOT NULL,
    verified_at    timestamptz NOT NULL,
    clean          boolean     NOT NULL,
    payload        jsonb       NOT NULL,                        -- the VerificationReport, whole
    schema_version integer     NOT NULL,
    recorded_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, report_id),
    FOREIGN KEY (tenant_id, trip_id) REFERENCES records.trip (tenant_id, trip_id)
);
CREATE INDEX verification_report_by_trip ON records.verification_report (tenant_id, trip_id, verified_at);

-- ------------------------------------------------------------------ tenancy
-- Enabled AND forced (forced: the owner is held to the policy too). One policy for reading and
-- writing. With no tenant set the setting is NULL or '', and no row has either.
DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['trip', 'approval', 'approval_transition', 'audit_event', 'verification_report'] LOOP
        EXECUTE format('ALTER TABLE records.%I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE records.%I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format(
            'CREATE POLICY tenant ON records.%I USING (tenant_id = (SELECT current_setting(''app.tenant_id'', true))) '
            'WITH CHECK (tenant_id = (SELECT current_setting(''app.tenant_id'', true)))', t);
    END LOOP;
END
$$;

-- ------------------------------------------------------------------ what the service may do
-- Nothing is granted by default: each line below is a decision.
REVOKE ALL ON ALL TABLES IN SCHEMA records FROM travelagent_app;
GRANT SELECT, INSERT                         ON records.trip                TO travelagent_app;
GRANT SELECT, INSERT                         ON records.approval            TO travelagent_app;
GRANT UPDATE (status, decision)              ON records.approval            TO travelagent_app;
GRANT SELECT                                 ON records.approval_transition TO travelagent_app;
GRANT SELECT, INSERT                         ON records.audit_event         TO travelagent_app;
GRANT SELECT, INSERT                         ON records.verification_report TO travelagent_app;
REVOKE ALL ON FUNCTION records.approval_log(), records.approval_guard() FROM PUBLIC;
