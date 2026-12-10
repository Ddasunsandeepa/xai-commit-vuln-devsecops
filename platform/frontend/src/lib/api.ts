import type {
  UserOut,
  OrganizationOut,
  MembershipOut,
  RepositoryOut,
  ScanOut,
  PublicRegistry,
  PublicModel,
} from "./api-types";
export class ApiError extends Error {
  constructor(public status: number) {
    super(errorMessage(status));
  }
}
export function errorMessage(status: number) {
  return (
    (
      {
        401: "Your session has expired. Sign in again.",
        403: "Your role does not permit this action.",
        404: "This resource is unavailable in the selected organization.",
        409: "This record already exists, has changed, or conflicts with an existing relationship.",
        422: "Check the entered values and try again.",
        503: "The service is temporarily unavailable. Please try again.",
      } as Record<number, string>
    )[status] ?? "The request could not be completed. Please try again."
  );
}
export async function api<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch("/api/backend" + path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    credentials: "same-origin",
    cache: "no-store",
    signal,
  });
  if (!response.ok) {
    if (response.status === 401 && typeof window !== "undefined")
      window.dispatchEvent(new Event("session-expired"));
    throw new ApiError(response.status);
  }
  return response.json();
}
export const endpoints = {
  me: () => api<UserOut>("/me"),
  organizations: (offset = 0, limit = 20) =>
    api<OrganizationOut[]>(`/organizations?limit=${limit}&offset=${offset}`),
  memberships: (offset = 0) =>
    api<MembershipOut[]>(`/me/memberships?limit=100&offset=${offset}`),
  repositories: (org: string, offset = 0) =>
    api<RepositoryOut[]>(
      `/organizations/${org}/repositories?limit=20&offset=${offset}`,
    ),
  scans: (org: string, offset = 0) =>
    api<ScanOut[]>(`/organizations/${org}/scan-jobs?limit=20&offset=${offset}`),
  models: (offset = 0) =>
    api<PublicRegistry>(`/models?limit=20&offset=${offset}`),
  model: (id: string, version: string) =>
    api<PublicModel>(
      `/models/${encodeURIComponent(id)}/versions/${encodeURIComponent(version)}`,
    ),
};
export type Role = "owner" | "admin" | "analyst" | "developer" | "viewer";
export function permissions(role?: string) {
  return {
    manage: role === "owner" || role === "admin",
    appointAdmin: role === "owner",
    requestScan: ["owner", "admin", "analyst", "developer"].includes(
      role ?? "",
    ),
  };
}
export function modelReady(model: Pick<PublicModel, "inference_readiness">) {
  return model.inference_readiness !== "disabled"
    ? "Unverified"
    : "Inference disabled";
}
