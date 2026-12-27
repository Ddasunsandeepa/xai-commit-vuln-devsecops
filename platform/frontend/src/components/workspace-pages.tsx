"use client";
import { useState } from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowUpRight,
  GitBranch,
  ScanLine,
  Boxes,
  ArrowRight,
  LockKeyhole,
  ShieldCheck,
  Archive,
  CircleX,
  Check,
  Copy,
  Search,
  Info,
} from "lucide-react";
import { api, endpoints, permissions, modelReady } from "@/lib/api";
import type { RepositoryOut, ScanOut, MembershipOut } from "@/lib/api-types";
import { useWorkspace } from "./providers";
import { ActionForm } from "./action-form";
import { Button } from "./ui/button";
import { Dialog } from "./ui/dialog";
import {
  Status,
  PageHeading,
  Empty,
  ErrorState,
  Loading,
  ExecutionNotice,
  Pagination,
  Back,
  DetailList,
  DateText,
  External,
} from "./common";
function TenantBoundary({ children }: { children: React.ReactNode }) {
  const w = useWorkspace();
  if (w.loading) return <Loading />;
  if (w.error) return <ErrorState error={w.error} />;
  if (!w.organization)
    return (
      <>
        <PageHeading
          eyebrow="GET STARTED"
          title="A workspace for your team"
          description="Create an organization to begin registering repositories and scan requests."
        />
        <div className="panel">
          <Empty
            title="No organization selected"
            description="Organizations keep memberships and repository records isolated."
            action={<ActionForm kind="organization" />}
          />
        </div>
      </>
    );
  return children;
}
function Collection({
  query,
  children,
}: {
  query: { isPending: boolean; error: Error | null; refetch: () => unknown };
  children: React.ReactNode;
}) {
  if (query.isPending) return <Loading />;
  if (query.error)
    return (
      <ErrorState error={query.error} retry={() => void query.refetch()} />
    );
  return children;
}
export function Overview() {
  const w = useWorkspace();
  const repos = useQuery({
    queryKey: ["tenant", w.organization?.id, "overview-repositories"],
    queryFn: () => endpoints.repositories(w.organization!.id),
    enabled: !!w.organization,
  });
  const jobs = useQuery({
    queryKey: ["tenant", w.organization?.id, "overview-scans"],
    queryFn: () => endpoints.scans(w.organization!.id),
    enabled: !!w.organization,
  });
  const models = useQuery({
    queryKey: ["models", 0],
    queryFn: () => endpoints.models(),
  });
  return (
    <TenantBoundary>
      <PageHeading
        eyebrow="WORKSPACE OVERVIEW"
        title="A clear view of every change."
        description="Repositories, analysis requests, and the evidence behind your security workflow."
        action={
          permissions(w.role).requestScan ? (
            <ActionForm kind="scan" />
          ) : undefined
        }
      />
      <ExecutionNotice />
      <div className="metric-grid">
        {[
          {
            label: "Repositories",
            value: repos.data
              ? String(repos.data.length) +
                (repos.data.length === 20 ? "+" : "")
              : "Not loaded",
            hint: "Registered in this organization",
            icon: GitBranch,
            href: "/repositories",
          },
          {
            label: "Scan requests",
            value: jobs.data
              ? String(jobs.data.length) + (jobs.data.length === 20 ? "+" : "")
              : "Not loaded",
            hint: "Requests, not completed analysis",
            icon: ScanLine,
            href: "/scans",
          },
          {
            label: "Model candidates",
            value: models.data?.total ?? "Not loaded",
            hint: "Research registry / inference disabled",
            icon: Boxes,
            href: "/models",
          },
        ].map((metric) => (
          <Link href={metric.href} key={metric.label} className="metric">
            <div>
              <span>{metric.label}</span>
              <metric.icon size={18} />
            </div>
            <strong>{metric.value}</strong>
            <p>
              {metric.hint}
              <ArrowUpRight size={14} />
            </p>
          </Link>
        ))}
      </div>
      <div className="overview-grid">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Scan requests</h2>
              <p>The current organization&apos;s registered requests</p>
            </div>
            <Link className="text-link" href="/scans">
              View all
              <ArrowRight size={14} />
            </Link>
          </div>
          <Collection query={jobs}>
            {jobs.data?.length ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Commit</th>
                      <th>Status</th>
                      <th>Requested</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.data.slice(0, 6).map((job) => (
                      <tr key={job.id}>
                        <td>
                          <Link
                            className="mono text-link"
                            href={`/scans/${job.id}`}
                          >
                            {job.commit_sha.slice(0, 10)}
                          </Link>
                        </td>
                        <td>
                          <Status
                            tone={
                              job.status === "pending" ? "warning" : "neutral"
                            }
                          >
                            {job.status}
                          </Status>
                        </td>
                        <td>
                          <DateText value={job.created_at} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty
                title="Your first request starts here"
                description="Register a repository, then create a scan request for a specific commit."
                action={
                  <Link href="/repositories" className="text-link">
                    Go to repositories
                    <ArrowRight size={14} />
                  </Link>
                }
              />
            )}
          </Collection>
        </section>
        <section className="panel evidence-panel">
          <div className="panel-heading">
            <div>
              <h2>Evidence, with context</h2>
              <p>A research platform with clear boundaries</p>
            </div>
            <ShieldCheck size={19} />
          </div>
          {[
            [
              "01",
              "Commit-level intelligence",
              "CodeJIT candidates target historically inferred vulnerability-contributing commits.",
            ],
            [
              "02",
              "Function-level evidence",
              "Big-Vul candidates classify function labels. Their scores are kept separate.",
            ],
            [
              "03",
              "Readiness before results",
              "No model is presented as ready based on metadata or checkpoint presence alone.",
            ],
          ].map(([n, title, text]) => (
            <div className="evidence-item" key={n}>
              <span className="evidence-number">{n}</span>
              <div>
                <h3>{title}</h3>
                <p>{text}</p>
              </div>
            </div>
          ))}
          <Link className="evidence-link" href="/models">
            Explore model registry
            <ArrowUpRight size={16} />
          </Link>
        </section>
      </div>
      <div className="workspace-strip">
        <LockKeyhole size={16} />
        <span>Organization-scoped access</span>
        <span className="strip-divider" />
        <span>
          Your role: <strong>{w.role ?? "Not resolved"}</strong>
        </span>
        <Link href="/members">
          Manage membership
          <ArrowRight size={14} />
        </Link>
      </div>
    </TenantBoundary>
  );
}
export function Organizations() {
  const w = useWorkspace();
  const [offset, setOffset] = useState(0);
  const query = useQuery({
    queryKey: ["organizations-page", offset],
    queryFn: () => endpoints.organizations(offset),
  });
  return (
    <>
      <PageHeading
        eyebrow="ACCESS & OWNERSHIP"
        title="Organizations"
        description="Separate teams, repositories, and access. One workspace at a time."
        action={<ActionForm kind="organization" />}
      />
      <section className="panel">
        <div className="panel-heading">
          <h2>Your organizations</h2>
          <span className="tag">Membership-based access</span>
        </div>
        <Collection query={query}>
          {query.data?.length ? (
            <>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Organization</th>
                      <th>Your role</th>
                      <th>Status</th>
                      <th>Created</th>
                      <th>
                        <span className="sr-only">Select</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {query.data.map((org) => (
                      <tr key={org.id}>
                        <td>
                          <div className="entity">
                            <span className="entity-icon">
                              {org.name.slice(0, 1).toUpperCase()}
                            </span>
                            <div>
                              <strong>{org.name}</strong>
                              <small>{org.slug}</small>
                            </div>
                          </div>
                        </td>
                        <td className="capitalize">
                          {w.memberships.find(
                            (m) => m.organization_id === org.id,
                          )?.role ?? "Not loaded"}
                        </td>
                        <td>
                          <Status
                            tone={org.status === "active" ? "good" : "neutral"}
                          >
                            {org.status}
                          </Status>
                        </td>
                        <td>
                          <DateText value={org.created_at} />
                        </td>
                        <td>
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={org.id === w.organization?.id}
                            onClick={() => void w.select(org.id)}
                          >
                            {org.id === w.organization?.id
                              ? "Selected"
                              : "Open workspace"}
                          </Button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                offset={offset}
                count={query.data.length}
                onPage={setOffset}
              />
            </>
          ) : (
            <Empty
              title="Create your first organization"
              description="You become its owner and can add teammates once their accounts exist."
            />
          )}
        </Collection>
      </section>
    </>
  );
}
export function Members() {
  const w = useWorkspace();
  const [offset, setOffset] = useState(0);
  const access = permissions(w.role);
  const query = useQuery({
    queryKey: ["tenant", w.organization?.id, "members", offset],
    queryFn: () =>
      api<MembershipOut[]>(
        `/organizations/${w.organization!.id}/memberships?limit=20&offset=${offset}`,
      ),
    enabled: !!w.organization && access.manage,
  });
  return (
    <TenantBoundary>
      <PageHeading
        eyebrow="ORGANIZATION ACCESS"
        title="Members"
        description="Roles belong to this organization. Identity-provider roles do not grant workspace access."
        action={access.manage ? <ActionForm kind="membership" /> : undefined}
      />
      {access.manage ? (
        <section className="panel">
          <div className="panel-heading">
            <h2>Organization memberships</h2>
            <span className="tag">Owner & admin access</span>
          </div>
          <Collection query={query}>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Account ID</th>
                    <th>Role</th>
                    <th>Joined</th>
                  </tr>
                </thead>
                <tbody>
                  {query.data?.map((m) => (
                    <tr key={m.id}>
                      <td className="mono">{m.user_id}</td>
                      <td>
                        <span className="role-label">{m.role}</span>
                      </td>
                      <td>
                        <DateText value={m.created_at} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pagination
              offset={offset}
              count={query.data?.length ?? 0}
              onPage={setOffset}
            />
          </Collection>
        </section>
      ) : (
        <section className="panel">
          <Empty
            title="Membership management is restricted"
            description={`Your ${w.role ?? "current"} role does not include membership management. Contact an owner or administrator.`}
          />
        </section>
      )}
      <div className="subtle-note">
        <Info size={15} />
        Membership removal, owner transfer and role editing are not available in
        this phase.
      </div>
    </TenantBoundary>
  );
}
export function Repositories() {
  const w = useWorkspace();
  const [offset, setOffset] = useState(0);
  const [filter, setFilter] = useState("");
  const query = useQuery({
    queryKey: ["tenant", w.organization?.id, "repositories", offset],
    queryFn: () => endpoints.repositories(w.organization!.id, offset),
    enabled: !!w.organization,
  });
  const rows = query.data?.filter((repo) =>
    (repo.name + repo.provider).toLowerCase().includes(filter.toLowerCase()),
  );
  return (
    <TenantBoundary>
      <PageHeading
        eyebrow="SOURCE INVENTORY"
        title="Repositories"
        description="A focused inventory of your organization's registered source repositories."
        action={
          permissions(w.role).manage ? (
            <ActionForm kind="repository" />
          ) : undefined
        }
      />
      <section className="panel">
        <div className="panel-heading">
          <h2>Repository inventory</h2>
          <div className="search-field">
            <Search size={15} />
            <input
              aria-label="Filter repositories on this page"
              placeholder="Filter this page..."
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </div>
        </div>
        <Collection query={query}>
          {rows?.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Repository</th>
                    <th>Provider</th>
                    <th>Preferred language</th>
                    <th>Status</th>
                    <th>Registered</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {rows.map((repo) => (
                    <tr key={repo.id}>
                      <td>
                        <Link
                          href={`/repositories/${repo.id}`}
                          className="entity"
                        >
                          <span className="entity-icon">
                            <GitBranch size={17} />
                          </span>
                          <div>
                            <strong>{repo.name}</strong>
                            <small>{repo.default_branch}</small>
                          </div>
                        </Link>
                      </td>
                      <td className="capitalize">{repo.provider}</td>
                      <td>{repo.preferred_language ?? "Not specified"}</td>
                      <td>
                        <Status
                          tone={repo.status === "active" ? "good" : "neutral"}
                        >
                          {repo.status}
                        </Status>
                      </td>
                      <td>
                        <DateText value={repo.created_at} />
                      </td>
                      <td>
                        <Link
                          aria-label={`Open ${repo.name}`}
                          href={`/repositories/${repo.id}`}
                          className="icon-button"
                        >
                          <ArrowUpRight size={16} />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty
              title={
                filter
                  ? "No matching repositories"
                  : "Your source inventory starts here"
              }
              description={
                filter
                  ? "Try a different filter. Search applies to the current page."
                  : "Register a repository to create commit-specific scan requests. Credentials are not required."
              }
              action={
                !filter && permissions(w.role).manage ? (
                  <ActionForm kind="repository" />
                ) : undefined
              }
            />
          )}
          <Pagination
            offset={offset}
            count={query.data?.length ?? 0}
            onPage={setOffset}
          />
        </Collection>
      </section>
    </TenantBoundary>
  );
}
function ConfirmAction({
  title,
  description,
  label,
  onConfirm,
  pending,
  error,
  icon,
}: {
  title: string;
  description: string;
  label: string;
  onConfirm: () => void;
  pending: boolean;
  error: Error | null;
  icon: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button variant="secondary" onClick={() => setOpen(true)}>
        {icon}
        {label}
      </Button>
      <Dialog
        open={open}
        onOpenChange={setOpen}
        title={title}
        description={description}
      >
        {error && (
          <p role="alert" className="field-error">
            {error.message}
          </p>
        )}
        <div className="dialog-actions">
          <Button variant="secondary" onClick={() => setOpen(false)}>
            Keep unchanged
          </Button>
          <Button variant="destructive" disabled={pending} onClick={onConfirm}>
            {pending ? "Working..." : label}
          </Button>
        </div>
      </Dialog>
    </>
  );
}

export function RepositoryDetail({ id }: { id: string }) {
  const w = useWorkspace();
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ["tenant", w.organization?.id, "repository", id],
    queryFn: () =>
      api<RepositoryOut>(
        `/organizations/${w.organization!.id}/repositories/${id}`,
      ),
    enabled: !!w.organization,
  });
  const archive = useMutation({
    mutationFn: () =>
      api(
        `/organizations/${w.organization!.id}/repositories/${id}/archive`,
        {},
      ),
    onSuccess: () => client.invalidateQueries({ queryKey: ["tenant"] }),
  });
  const repo = query.data;
  return (
    <TenantBoundary>
      <Back href="/repositories">Repositories</Back>
      <Collection query={query}>
        {repo && (
          <>
            <PageHeading
              eyebrow="REPOSITORY DETAILS"
              title={repo.name}
              description="Registration metadata and available repository actions."
              action={
                <div className="action-row">
                  {repo.status === "active" && permissions(w.role).manage && (
                    <ConfirmAction
                      title="Archive this repository?"
                      description="New scan requests will be blocked. Existing records will be retained."
                      label="Archive repository"
                      onConfirm={() => archive.mutate()}
                      pending={archive.isPending}
                      error={archive.error}
                      icon={<Archive size={16} />}
                    />
                  )}
                  {repo.status === "active" &&
                    permissions(w.role).requestScan && (
                      <ActionForm kind="scan" repositoryId={id} />
                    )}
                </div>
              }
            />
            <section className="panel detail-panel">
              <DetailList
                items={[
                  [
                    "Status",
                    <Status
                      key="status"
                      tone={repo.status === "active" ? "good" : "neutral"}
                    >
                      {repo.status}
                    </Status>,
                  ],
                  ["Provider", repo.provider],
                  [
                    "Repository URL",
                    <External key="url" href={repo.url}>
                      {repo.url}
                    </External>,
                  ],
                  ["External ID", <code key="id">{repo.external_id}</code>],
                  ["Default branch", repo.default_branch],
                  [
                    "Preferred language",
                    repo.preferred_language ?? "Not specified",
                  ],
                  [
                    "Registered",
                    <DateText key="date" value={repo.created_at} />,
                  ],
                  [
                    "Organization ID",
                    <code key="org">{repo.organization_id}</code>,
                  ],
                ]}
              />
            </section>
            <div className="subtle-note">
              <Info size={15} />
              Registration does not fetch source code or establish an
              integration. Language preferences do not validate model support.
            </div>
          </>
        )}
      </Collection>
    </TenantBoundary>
  );
}
export function Scans() {
  const w = useWorkspace();
  const [offset, setOffset] = useState(0);
  const query = useQuery({
    queryKey: ["tenant", w.organization?.id, "scans", offset],
    queryFn: () => endpoints.scans(w.organization!.id, offset),
    enabled: !!w.organization,
  });
  return (
    <TenantBoundary>
      <PageHeading
        eyebrow="ANALYSIS WORKFLOW"
        title="Scan jobs"
        description="Traceable requests for individual commits. Execution is a separate capability."
        action={
          permissions(w.role).requestScan ? (
            <ActionForm kind="scan" />
          ) : undefined
        }
      />
      <ExecutionNotice />
      <section className="panel">
        <div className="panel-heading">
          <h2>Scan requests</h2>
          <span className="tag">No execution worker</span>
        </div>
        <Collection query={query}>
          {query.data?.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Commit SHA</th>
                    <th>Repository ID</th>
                    <th>Trigger</th>
                    <th>Status</th>
                    <th>Requested</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {query.data.map((job) => (
                    <tr key={job.id}>
                      <td>
                        <Link
                          className="mono text-link"
                          href={`/scans/${job.id}`}
                        >
                          {job.commit_sha.slice(0, 12)}
                        </Link>
                        {job.binding && <div className="muted">{job.binding.candidate}</div>}
                      </td>
                      <td className="mono muted">
                        {job.repository_id.slice(0, 8)}
                      </td>
                      <td className="capitalize">{job.trigger_type}</td>
                      <td>
                        <Status
                          tone={
                            job.status === "pending" ? "warning" : "neutral"
                          }
                        >
                          {job.status}
                        </Status>
                      </td>
                      <td>
                        <DateText value={job.created_at} />
                      </td>
                      <td>
                        <Link
                          href={`/scans/${job.id}`}
                          className="icon-button"
                          aria-label={`View scan ${job.id}`}
                        >
                          <ArrowUpRight size={16} />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty
              title="No scan requests yet"
              description="Choose an active repository and a full commit SHA to register a pending request. No analysis will run."
            />
          )}
          <Pagination
            offset={offset}
            count={query.data?.length ?? 0}
            onPage={setOffset}
          />
        </Collection>
      </section>
    </TenantBoundary>
  );
}
export function ScanDetail({ id }: { id: string }) {
  const w = useWorkspace();
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ["tenant", w.organization?.id, "scan", id],
    queryFn: () =>
      api<ScanOut>(`/organizations/${w.organization!.id}/scan-jobs/${id}`),
    enabled: !!w.organization,
  });
  const cancel = useMutation({
    mutationFn: () =>
      api(`/organizations/${w.organization!.id}/scan-jobs/${id}/cancel`, {}),
    onSuccess: () => client.invalidateQueries({ queryKey: ["tenant"] }),
  });
  const job = query.data;
  return (
    <TenantBoundary>
      <Back href="/scans">Scan jobs</Back>
      <Collection query={query}>
        {job && (
          <>
            <PageHeading
              eyebrow="SCAN REQUEST"
              title={`Commit ${job.commit_sha.slice(0, 10)}`}
              description="Request metadata, lifecycle state, and analysis availability."
              action={
                job.status === "pending" && permissions(w.role).requestScan ? (
                  <ConfirmAction
                    title="Cancel this request?"
                    description="The pending request will be marked cancelled. No model execution has taken place."
                    label="Cancel request"
                    onConfirm={() => cancel.mutate()}
                    pending={cancel.isPending}
                    error={cancel.error}
                    icon={<CircleX size={16} />}
                  />
                ) : undefined
              }
            />
            <ExecutionNotice />
            <div className="overview-grid">
              <section className="panel detail-panel">
                <h2>Request details</h2>
                <DetailList
                  items={[
                    [
                      "Status",
                      <Status
                        key="s"
                        tone={job.status === "pending" ? "warning" : "neutral"}
                      >
                        {job.status}
                      </Status>,
                    ],
                    ["Commit SHA", <code key="sha">{job.commit_sha}</code>],
                    ...(job.binding ? [
                      ["Candidate", `${job.binding.candidate} · ${job.binding.version}`],
                      ["Input mode", job.binding.mode],
                      ["Input digest", <code key="digest">{job.binding.input_sha256}</code>],
                      ["Languages", job.binding.detected_languages.join(", ") || "Unknown"],
                      ["Compatibility", job.binding.compatibility === "compatible" ? "Compatible" : "Insufficient language evidence"],
                      ["Development", `Verified on Kaggle T4 · ${job.binding.development_profile}`],
                      ["Deployment", "Unavailable · inference disabled"],
                      ["Binding", job.binding.state === "cancelled" ? "Cancelled" : "Awaiting eligible executor"],
                    ] satisfies [string, React.ReactNode][] : []),
                    [
                      "Repository",
                      <Link
                        key="r"
                        className="text-link"
                        href={`/repositories/${job.repository_id}`}
                      >
                        {job.repository_id.slice(0, 12)}
                        <ArrowUpRight size={14} />
                      </Link>,
                    ],
                    ["Trigger", job.trigger_type],
                    ["Created", <DateText key="c" value={job.created_at} />],
                    [
                      "Started",
                      job.started_at ? (
                        <DateText key="st" value={job.started_at} />
                      ) : (
                        "Not started"
                      ),
                    ],
                    [
                      "Completed",
                      job.completed_at ? (
                        <DateText key="co" value={job.completed_at} />
                      ) : (
                        "Not completed"
                      ),
                    ],
                  ]}
                />
              </section>
              <section className="panel">
                <Empty
                  title="No analysis results"
                  description="Inference has not been integrated. Risk scores, findings, and explanations are unavailable for this request."
                />
              </section>
            </div>
          </>
        )}
      </Collection>
    </TenantBoundary>
  );
}
export function Models() {
  const [offset, setOffset] = useState(0);
  const [category, setCategory] = useState("all");
  const query = useQuery({
    queryKey: ["models", offset],
    queryFn: () => endpoints.models(offset),
  });
  const models = query.data?.models.filter(
    (m) => category === "all" || m.training_dataset === category,
  );
  return (
    <>
      <PageHeading
        eyebrow="RESEARCH EVIDENCE"
        title="Model registry"
        description="An honest inventory of model candidates, their scope, and what is still unverified."
      />
      <div className="notice">
        <span className="notice-symbol">
          <LockKeyhole size={16} />
        </span>
        <div>
          <strong>No model is approved for inference</strong>
          <p>
            Recorded thresholds are research metadata, not deployed decision
            policies. Artifact presence does not establish readiness.
          </p>
        </div>
      </div>
      <section className="panel">
        <div className="panel-heading">
          <div
            className="segmented"
            role="group"
            aria-label="Model evidence category"
          >
            {[
              ["all", "All candidates"],
              ["CodeJIT", "Commit-level"],
              ["Big-Vul", "Function-level"],
            ].map(([value, label]) => (
              <button
                key={value}
                aria-pressed={category === value}
                onClick={() => setCategory(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <span className="tag">
            {query.data?.total ?? "Not loaded"} registered
          </span>
        </div>
        <Collection query={query}>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model candidate</th>
                  <th>Evidence</th>
                  <th>Artifacts</th>
                  <th>Readiness</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {models?.map((model) => (
                  <tr key={model.model_id + model.model_version}>
                    <td>
                      <Link
                        className="model-name"
                        href={`/models/${model.model_id}/${model.model_version}`}
                      >
                        <strong>{model.model_id}</strong>
                        <small className="mono">{model.model_version}</small>
                      </Link>
                    </td>
                    <td>
                      <span className="evidence-tag">
                        {model.training_dataset === "CodeJIT"
                          ? "Commit-level"
                          : "Function-level"}
                      </span>
                    </td>
                    <td>
                      <Status
                        tone={
                          model.availability === "missing_weights"
                            ? "warning"
                            : "neutral"
                        }
                      >
                        {model.availability.replaceAll("_", " ")}
                      </Status>
                    </td>
                    <td>
                      <span className="muted">{modelReady(model)}</span>
                    </td>
                    <td>
                      <Link
                        className="icon-button"
                        href={`/models/${model.model_id}/${model.model_version}`}
                        aria-label={`Inspect ${model.model_id}`}
                      >
                        <ArrowUpRight size={16} />
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination
            offset={offset}
            count={query.data?.models.length ?? 0}
            total={query.data?.total}
            onPage={setOffset}
          />
        </Collection>
      </section>
      <div className="subtle-note">
        <Info size={15} />
        Language compatibility and experimental validation are separate. No
        tokenizer-based language support claim is made.
      </div>
    </>
  );
}
export function ModelDetail({ id, version }: { id: string; version: string }) {
  const query = useQuery({
    queryKey: ["model", id, version],
    queryFn: () => endpoints.model(id, version),
  });
  const model = query.data;
  return (
    <>
      <Back href="/models">Model registry</Back>
      <Collection query={query}>
        {model && (
          <>
            <PageHeading
              eyebrow={
                model.training_dataset === "CodeJIT"
                  ? "COMMIT-LEVEL EVIDENCE"
                  : "FUNCTION-LEVEL EVIDENCE"
              }
              title={model.model_id}
              description={model.model_version}
            />
            <div className="overview-grid">
              <section className="panel detail-panel">
                <h2>Model contract</h2>
                <DetailList
                  items={[
                    ["Architecture", model.architecture ?? "Unverified"],
                    ["Training dataset", model.training_dataset],
                    [
                      "Prediction target",
                      model.prediction_target.replaceAll("_", " "),
                    ],
                    ["Input mode", model.input_mode.replaceAll("_", " ")],
                    ...(model.binding_candidate ? [
                      ["Scan binding", `${model.binding_candidate} · ${model.binding_version}`],
                      ["Development", "Verified on reviewed Kaggle T4 profile"],
                      ["Deployment", "Unavailable"],
                    ] satisfies [string, React.ReactNode][] : []),
                    ["Preprocessing", model.preprocessing_version ?? "Unknown"],
                    ["Maximum tokens", model.max_token_length ?? "Unknown"],
                    [
                      "Patch byte limit",
                      model.raw_patch_byte_limit?.toLocaleString() ??
                        "Not recorded",
                    ],
                    [
                      "Catalog message budget",
                      model.message_token_budget ?? "Not recorded",
                    ],
                    [
                      "Catalog threshold",
                      model.decision_threshold ?? "Unknown",
                    ],
                    ["Deployment policy", "Not selected"],
                    ["Calibration", model.calibration_status],
                  ]}
                />
              </section>
              <div className="detail-stack">
                <section className="panel detail-panel">
                  <h2>Readiness gates</h2>
                  <DetailList
                    items={[
                      ["Artifacts", model.availability.replaceAll("_", " ")],
                      ["Integrity", model.artifact_integrity],
                      ["Compatibility", model.configuration_compatibility],
                      [
                        "Inference",
                        <Status key="i" tone="warning">
                          Disabled
                        </Status>,
                      ],
                    ]}
                  />
                </section>
                <section className="panel detail-panel">
                  <h2>Language evidence</h2>
                  <p>{model.language_evidence}</p>
                  <DetailList
                    items={[
                      [
                        "Candidate compatibility",
                        model.compatible_languages.join(", ") || "Unknown",
                      ],
                      [
                        "Validated languages",
                        model.validated_languages.join(", ") ||
                          "None established",
                      ],
                    ]}
                  />
                </section>
              </div>
            </div>
            <section className="panel limitations">
              <h2>Known limitations</h2>
              <ul>
                {model.known_limitations.map((limitation, index) => (
                  <li key={index}>{limitation}</li>
                ))}
              </ul>
            </section>
          </>
        )}
      </Collection>
    </>
  );
}
export function Settings() {
  const w = useWorkspace();
  const user = useQuery({ queryKey: ["me"], queryFn: endpoints.me });
  const [copied, setCopied] = useState(false);
  return (
    <>
      <PageHeading
        eyebrow="ACCOUNT & WORKSPACE"
        title="Settings"
        description="Your identity, organization access, and current platform boundaries."
      />
      <div className="overview-grid">
        <section className="panel detail-panel">
          <h2>Your account</h2>
          <Collection query={user}>
            {user.data && (
              <>
                <DetailList
                  items={[
                    ["Display name", user.data.display_name],
                    ["Email", user.data.email || "Not supplied"],
                    [
                      "Account status",
                      user.data.active ? "Active" : "Inactive",
                    ],
                    [
                      "Account ID",
                      <div key="id" className="copy-row">
                        <code>{user.data.id}</code>
                        <button
                          className="icon-button"
                          aria-label="Copy account ID"
                          onClick={async () => {
                            try {
                              await navigator.clipboard.writeText(
                                user.data!.id,
                              );
                              setCopied(true);
                            } catch {
                              setCopied(false);
                            }
                          }}
                        >
                          {copied ? <Check size={15} /> : <Copy size={15} />}
                        </button>
                      </div>,
                    ],
                  ]}
                />
                <p className="field-hint">
                  Share your account ID with an organization owner to receive a
                  membership.
                </p>
              </>
            )}
          </Collection>
        </section>
        <section className="panel detail-panel">
          <h2>Current workspace</h2>
          <DetailList
            items={[
              ["Organization", w.organization?.name ?? "None selected"],
              ["Your role", w.role ?? "Not resolved"],
              ["Authentication", "Keycloak / Authorization Code + PKCE"],
              ["Session storage", "Server-side / HTTP-only cookie"],
              ["Model execution", "Not enabled"],
              ["Background workers", "Not enabled"],
            ]}
          />
        </section>
      </div>
      <section className="panel detail-panel settings-boundary">
        <LockKeyhole size={22} />
        <div>
          <h2>A deliberate research boundary</h2>
          <p>
            This workspace does not expose research datasets, checkpoints,
            frozen manifests, or the independent test allocation. Model recovery
            and evaluation are operator-controlled workflows.
          </p>
        </div>
      </section>
    </>
  );
}
