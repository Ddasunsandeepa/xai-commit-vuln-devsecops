"use client";
import { useState } from "react";
import { useForm, useWatch } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, LoaderCircle } from "lucide-react";
import { Dialog } from "./ui/dialog";
import { Button } from "./ui/button";
import { useWorkspace } from "./providers";
import { api, endpoints, permissions } from "@/lib/api";
import type { RepositoryOut } from "@/lib/api-types";
type Kind = "organization" | "repository" | "membership" | "scan";
const labels = {
  organization: "Create organization",
  repository: "Register repository",
  membership: "Add member",
  scan: "Request scan",
};
const descriptions = {
  organization: "Create a workspace. You will become its owner.",
  repository:
    "Register repository metadata. No repository access or code fetching is configured.",
  membership:
    "Add an existing account by its user ID. The account must sign in once before it can be added.",
  scan: "Create a pending request. Model execution is not enabled.",
};
function formSchema(kind: Kind) {
  return z
    .object({
      name: z.string().optional(),
      slug: z.string().optional(),
      user_id: z.string().optional(),
      role: z.string().optional(),
      provider: z.string().optional(),
      external_id: z.string().optional(),
      url: z.string().optional(),
      default_branch: z.string().optional(),
      preferred_language: z.string().optional(),
      repository_id: z.string().optional(),
      commit_sha: z.string().optional(),
      mode: z.enum(["", "code", "message", "combined"]).optional(),
      candidate: z.string().optional(),
    })
    .superRefine((value, ctx) => {
      const required =
        kind === "organization"
          ? ["name", "slug"]
          : kind === "repository"
            ? ["name", "provider", "external_id", "url", "default_branch"]
            : kind === "membership"
              ? ["user_id", "role"]
              : ["repository_id", "commit_sha"];
      if (kind === "scan" && value.mode) required.push("candidate");
      for (const key of required) {
        if (!value[key as keyof typeof value]?.trim())
          ctx.addIssue({
            code: "custom",
            path: [key],
            message: "This field is required",
          });
      }
      if (
        kind === "organization" &&
        value.slug &&
        !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(value.slug)
      )
        ctx.addIssue({
          code: "custom",
          path: ["slug"],
          message: "Use lowercase letters, numbers and single hyphens",
        });
      if (
        kind === "membership" &&
        value.user_id &&
        !z.uuid().safeParse(value.user_id).success
      )
        ctx.addIssue({
          code: "custom",
          path: ["user_id"],
          message: "Enter a valid account UUID",
        });
      if (
        kind === "scan" &&
        value.commit_sha &&
        !/^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$/.test(value.commit_sha)
      )
        ctx.addIssue({
          code: "custom",
          path: ["commit_sha"],
          message: "Enter a full 40- or 64-character hexadecimal SHA",
        });
      if (kind === "repository" && value.url) {
        try {
          const u = new URL(value.url);
          if (
            u.protocol !== "https:" ||
            u.username ||
            u.password ||
            u.search ||
            u.hash
          )
            throw Error();
        } catch {
          ctx.addIssue({
            code: "custom",
            path: ["url"],
            message: "Use an HTTPS URL without credentials, query or fragment",
          });
        }
      }
    });
}
type Values = z.infer<ReturnType<typeof formSchema>>;
export function ActionForm({
  kind,
  repositoryId,
}: {
  kind: Kind;
  repositoryId?: string;
}) {
  const [open, setOpen] = useState(false);
  const workspace = useWorkspace();
  const client = useQueryClient();
  const form = useForm<Values>({
    resolver: zodResolver(formSchema(kind)),
    defaultValues: {
      provider: "github",
      default_branch: "main",
      role: "viewer",
      repository_id: repositoryId ?? "",
      mode: "",
      candidate: "",
    },
  });
  const repositories = useQuery({
    queryKey: ["tenant", workspace.organization?.id, "scan-repositories"],
    queryFn: () =>
      api<RepositoryOut[]>(
        `/organizations/${workspace.organization!.id}/repositories?limit=100`,
      ),
    enabled: open && kind === "scan" && Boolean(workspace.organization),
  });
  const models = useQuery({
    queryKey: ["models", 0],
    queryFn: () => endpoints.models(),
    enabled: open && kind === "scan",
  });
  const mode = useWatch({ control: form.control, name: "mode" });
  const candidates = (models.data?.models ?? []).filter(
    (model) => model.binding_candidate && model.binding_version && model.input_mode === mode,
  );
  const mutation = useMutation({
    mutationFn: async (values: Values) => {
      if (kind === "organization")
        return api("/organizations", {
          name: values.name?.trim(),
          slug: values.slug?.trim(),
        });
      const base = `/organizations/${workspace.organization!.id}`;
      if (kind === "repository")
        return api(base + "/repositories", {
          name: values.name?.trim(),
          provider: values.provider,
          external_id: values.external_id?.trim(),
          url: values.url?.trim(),
          default_branch: values.default_branch?.trim(),
          preferred_language: values.preferred_language?.trim() || null,
        });
      if (kind === "membership")
        return api(base + "/memberships", {
          user_id: values.user_id?.trim(),
          role: values.role,
        });
      const candidate = candidates.find((model) => model.binding_candidate === values.candidate);
      if (values.mode && (!candidate || candidate.input_mode !== values.mode))
        throw new Error("Select a candidate for this input mode.");
      return api(base + "/scan-jobs", {
        repository_id: values.repository_id,
        commit_sha: values.commit_sha?.trim(),
        trigger_type: "manual",
        model: values.mode && candidate
          ? { candidate: candidate.binding_candidate, version: candidate.binding_version, mode: values.mode }
          : undefined,
      });
    },
    onSuccess: async () => {
      await Promise.all([
        client.invalidateQueries({ queryKey: ["tenant"] }),
        client.invalidateQueries({ queryKey: ["organizations"] }),
        client.invalidateQueries({ queryKey: ["organizations-page"] }),
        client.invalidateQueries({ queryKey: ["my-memberships"] }),
      ]);
      setOpen(false);
      form.reset();
    },
  });
  const fields: Array<{
    name: keyof Values;
    label: string;
    placeholder?: string;
    hint?: string;
    options?: Array<[string, string]>;
    max?: number;
  }> =
    kind === "organization"
      ? [
          {
            name: "name",
            label: "Organization name",
            placeholder: "e.g. Platform security",
            max: 200,
          },
          {
            name: "slug",
            label: "Workspace slug",
            placeholder: "platform-security",
            hint: "A unique, lowercase workspace identifier.",
            max: 80,
          },
        ]
      : kind === "membership"
        ? [
            {
              name: "user_id",
              label: "Account ID",
              placeholder: "Account UUID",
              hint: "Ask the user for their account ID from Settings.",
            },
            {
              name: "role",
              label: "Organization role",
              options: [
                ...(permissions(workspace.role).appointAdmin
                  ? [["admin", "Admin"] as [string, string]]
                  : []),
                ["analyst", "Analyst"],
                ["developer", "Developer"],
                ["viewer", "Viewer"],
              ],
            },
          ]
        : kind === "repository"
          ? [
              {
                name: "name",
                label: "Repository name",
                placeholder: "e.g. payment-service",
                max: 200,
              },
              {
                name: "provider",
                label: "Provider",
                options: [
                  ["github", "GitHub"],
                  ["gitlab", "GitLab"],
                  ["bitbucket", "Bitbucket"],
                  ["other", "Other"],
                ],
              },
              {
                name: "external_id",
                label: "Provider repository ID",
                placeholder: "Provider's stable repository identifier",
                max: 255,
              },
              {
                name: "url",
                label: "Repository URL",
                placeholder: "https://github.com/organization/repository",
                max: 1000,
              },
              { name: "default_branch", label: "Default branch", max: 255 },
              {
                name: "preferred_language",
                label: "Preferred language (optional)",
                placeholder: "e.g. C++",
                hint: "A preference does not establish validated model support.",
                max: 40,
              },
            ]
          : [
              {
                name: "repository_id",
                label: "Repository",
                options: (repositories.data ?? [])
                  .filter((repo) => repo.status === "active")
                  .map((repo) => [repo.id, repo.name]),
              },
              {
                name: "commit_sha",
                label: "Commit SHA",
                placeholder: "Full commit hash",
                hint: mode
                  ? "For model binding, use the registered synthetic fixture and its full commit SHA."
                  : "Request only. No code is fetched or analyzed.",
                max: 64,
              },
              {
                name: "mode",
                label: "Analysis input",
                options: [
                  ["", "Request only (no model binding)"],
                  ["code", "Code only"],
                  ["message", "Message only"],
                  ["combined", "Message and code"],
                ],
              },
              ...(mode ? [{
                name: "candidate" as const,
                label: "Model candidate",
                options: candidates.map((model): [string, string] => [
                  model.binding_candidate!, `${model.binding_candidate} · ${model.binding_version}`,
                ]),
                hint: "Development verified on Kaggle T4. Language support is unverified. Deployment unavailable and inference disabled.",
              }] : []),
            ];
  return (
    <>
      <Button
        onClick={() => {
          mutation.reset();
          setOpen(true);
        }}
      >
        <Plus size={16} />
        {labels[kind]}
      </Button>
      <Dialog
        open={open}
        onOpenChange={(value) => {
          if (!mutation.isPending) setOpen(value);
        }}
        title={labels[kind]}
        description={descriptions[kind]}
      >
        <form
          onSubmit={form.handleSubmit((value) => mutation.mutate(value))}
          className="action-form"
        >
          {fields.map((field) => (
            <div className="field" key={field.name}>
              <label htmlFor={`field-${field.name}`}>{field.label}</label>
              {field.options ? (
                <select
                  id={`field-${field.name}`}
                  {...form.register(field.name, {
                    onChange: () => {
                      if (field.name === "mode") form.setValue("candidate", "");
                    },
                  })}
                  aria-invalid={!!form.formState.errors[field.name]}
                >
                  {field.name === "candidate" && (
                    <option value="">
                      {models.isError ? "Model catalog unavailable" : "Select a candidate"}
                    </option>
                  )}
                  {field.name === "repository_id" && (
                    <option value="">
                      {repositories.isPending
                        ? "Loading repositories..."
                        : "Select a repository"}
                    </option>
                  )}
                  {field.options.map(([value, label]) => (
                    <option key={value} value={value}>
                      {label}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id={`field-${field.name}`}
                  {...form.register(field.name)}
                  placeholder={field.placeholder}
                  maxLength={field.max}
                  autoComplete="off"
                  aria-invalid={!!form.formState.errors[field.name]}
                />
              )}
              {field.hint && <span className="field-hint">{field.hint}</span>}
              {form.formState.errors[field.name] && (
                <span role="alert" className="field-error">
                  {form.formState.errors[field.name]?.message}
                </span>
              )}
            </div>
          ))}
          {repositories.error && kind === "scan" && (
            <p role="alert" className="field-error">
              {repositories.error.message}
            </p>
          )}
          {mutation.error && (
            <p role="alert" className="field-error">
              {mutation.error.message}
            </p>
          )}
          <div className="dialog-actions">
            <Button
              type="button"
              variant="secondary"
              disabled={mutation.isPending}
              onClick={() => setOpen(false)}
            >
              Cancel
            </Button>
            <Button disabled={mutation.isPending}>
              {mutation.isPending && (
                <LoaderCircle size={15} className="spin" />
              )}
              {labels[kind]}
            </Button>
          </div>
        </form>
      </Dialog>
    </>
  );
}
