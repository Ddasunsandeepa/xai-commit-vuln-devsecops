import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import { QueryClient } from "@tanstack/react-query";
const mocks = vi.hoisted(() => ({ session: vi.fn() }));
vi.mock("@/lib/server/auth", () => ({ session: mocks.session }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), refresh: vi.fn(), push: vi.fn() }),
  redirect: (path: string) => {
    throw new Error("redirect:" + path);
  },
}));
import {
  api,
  ApiError,
  permissions,
  errorMessage,
  modelReady,
} from "@/lib/api";
import { switchTenant } from "@/components/providers";
import { ExecutionNotice } from "@/components/common";
import ConsoleLayout from "@/app/(console)/layout";
import { GET as sessionResponse } from "@/app/api/session/route";
import { allowedPath } from "@/lib/server/proxy-policy";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.clearAllMocks();
});
describe("role-aware actions", () => {
  it("grants repository management only to owners/admins", () => {
    expect(permissions("owner").manage).toBe(true);
    expect(permissions("admin").manage).toBe(true);
    expect(permissions("analyst").manage).toBe(false);
  });
  it("keeps viewers read only and unresolved roles conservative", () => {
    expect(permissions("viewer")).toEqual({
      manage: false,
      appointAdmin: false,
      requestScan: false,
    });
    expect(permissions().requestScan).toBe(false);
  });
  it("allows developers to request scans but not appoint administrators", () => {
    expect(permissions("developer").requestScan).toBe(true);
    expect(permissions("admin").appointAdmin).toBe(false);
  });
});
it("removes tenant-scoped cache before selecting another organization", async () => {
  const client = new QueryClient();
  client.setQueryData(["tenant", "a", "repos"], ["synthetic-repo"]);
  client.setQueryData(["models"], ["synthetic-model"]);
  const select = vi.fn(() =>
    expect(client.getQueryData(["tenant", "a", "repos"])).toBeUndefined(),
  );
  await switchTenant(client, select);
  expect(select).toHaveBeenCalledOnce();
  expect(client.getQueryData(["models"])).toEqual(["synthetic-model"]);
});
it.each([401, 403, 404, 409, 422, 503])(
  "maps API status %s to actionable sanitized errors",
  async (status) => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("private diagnostic", { status })),
    );
    await expect(api("/organizations")).rejects.toBeInstanceOf(ApiError);
    expect(errorMessage(status)).not.toContain("private diagnostic");
  },
);
it("notifies session expiry on an API 401", async () => {
  const listener = vi.fn();
  window.addEventListener("session-expired", listener);
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response("", { status: 401 })),
  );
  await expect(api("/me")).rejects.toThrow();
  expect(listener).toHaveBeenCalledOnce();
  window.removeEventListener("session-expired", listener);
});
it("protects console navigation without a server session", async () => {
  mocks.session.mockResolvedValue(null);
  await expect(
    ConsoleLayout({ children: <div>Private data</div> }),
  ).rejects.toThrow("redirect:/login");
});
it("redirects failed session infrastructure without exposing details", async () => {
  mocks.session.mockRejectedValue(new Error("private database configuration"));
  await expect(ConsoleLayout({ children: null })).rejects.toThrow(
    "redirect:/login?reason=unavailable",
  );
});
it("session state never serializes tokens", async () => {
  mocks.session.mockResolvedValue({
    accessToken: "synthetic-secret",
    refreshToken: "synthetic-refresh",
    accessExpires: 123,
    profile: { name: "Synthetic", email: "synthetic@example.invalid" },
  });
  const response = await sessionResponse();
  const value = await response.text();
  expect(value).toContain('"authenticated":true');
  expect(value).not.toContain("synthetic-secret");
  expect(value).not.toContain("synthetic-refresh");
});
it("exposes an expired session as unauthenticated", async () => {
  mocks.session.mockResolvedValue(null);
  expect(await (await sessionResponse()).json()).toEqual({
    authenticated: false,
  });
});
it("explicitly keeps scan execution unavailable without risk scores", () => {
  render(<ExecutionNotice />);
  expect(screen.getByText("Scan execution is not enabled")).toBeInTheDocument();
  expect(
    screen.getByText(/No model analysis, risk scores, or findings/),
  ).toBeInTheDocument();
});
it("does not turn metadata into inference readiness", () => {
  expect(modelReady({ inference_readiness: "disabled" })).toBe(
    "Inference disabled",
  );
});
it("allows only real backend routes in the proxy", () => {
  expect(allowedPath("/me/memberships", "GET")).toBe(true);
  expect(allowedPath("/models", "POST")).toBe(false);
  expect(allowedPath("/../internal", "GET")).toBe(false);
  expect(allowedPath("https://example.invalid", "GET")).toBe(false);
});

describe("server configuration boundaries", () => {
  async function setup() {
    for (const [key, value] of Object.entries({
      DEPLOYMENT_ENV: "development",
      APP_ORIGIN: "http://127.0.0.1:3100",
      API_BASE_URL: "http://127.0.0.1:8002/api/v1",
      OIDC_ISSUER: "http://127.0.0.1:8180/realms/vulnintel",
      OIDC_CLIENT_ID: "vulnintel-web",
      SESSION_SECRET: "synthetic-test-secret-of-at-least-32-characters",
      REDIS_URL: "redis://127.0.0.1:56379/1",
      ALLOW_LOOPBACK_HTTP: "true",
    }))
      vi.stubEnv(key, value);
    return import("@/lib/server/config");
  }
  it("rejects production loopback exceptions", async () => {
    const { configuration } = await setup();
    vi.stubEnv("DEPLOYMENT_ENV", "production");
    expect(() => configuration()).toThrow();
  });
  it("rejects non-loopback HTTP identity providers", async () => {
    const { configuration } = await setup();
    vi.stubEnv("OIDC_ISSUER", "http://example.invalid/realms/vulnintel");
    expect(() => configuration()).toThrow();
  });
  it("rejects cross-origin mutations", async () => {
    const { requireSameOrigin } = await setup();
    expect(() =>
      requireSameOrigin(
        new Request("http://127.0.0.1:3100/api/auth/logout", {
          method: "POST",
          headers: { Origin: "https://attacker.invalid" },
        }),
      ),
    ).toThrow();
  });
  it("requires an explicit matching Origin for mutations", async () => {
    const { requireSameOrigin } = await setup();
    expect(() =>
      requireSameOrigin(
        new Request("http://127.0.0.1:3100/api/auth/logout", {
          method: "POST",
        }),
      ),
    ).toThrow();
    expect(() =>
      requireSameOrigin(
        new Request("http://127.0.0.1:3100/api/auth/logout", {
          method: "POST",
          headers: { Origin: "http://127.0.0.1:3100" },
        }),
      ),
    ).not.toThrow();
  });
});
