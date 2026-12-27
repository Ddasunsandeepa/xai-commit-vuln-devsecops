import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ActionForm } from "@/components/action-form";
import { ScanDetail } from "@/components/workspace-pages";

vi.mock("@/components/providers", () => ({
  useWorkspace: () => ({ organization: { id: "org" }, role: "analyst" }),
}));

const commit = "9c1f6c2190145637bfdbd59b631385b0923e545d";
const selection = { candidate: "graphcodebert_code", version: "e12-original-v1", mode: "code" };
const models = [
  { binding_candidate: selection.candidate, binding_version: selection.version, input_mode: "code" },
  { binding_candidate: "codebert_message", binding_version: selection.version, input_mode: "message" },
  { binding_candidate: null, binding_version: null, input_mode: "function" },
];

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function show(element: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}>{element}</QueryClientProvider>);
}

it("requires explicit model selection and clears it when the input mode changes", async () => {
  const fetch = vi.fn(async (path: string, options: RequestInit) => {
    if (options.method === "POST") return Response.json({}, { status: 201 });
    if (path.includes("/models")) return Response.json({ models });
    if (path.includes("/repositories")) return Response.json([{ id: "repo", name: "Fixture", status: "active" }]);
    throw new Error("Unexpected API call");
  });
  vi.stubGlobal("fetch", fetch);
  show(<ActionForm kind="scan" />);
  fireEvent.click(screen.getByRole("button", { name: "Request scan" }));
  await screen.findByRole("option", { name: "Fixture" });
  fireEvent.change(screen.getByLabelText("Repository"), { target: { value: "repo" } });
  fireEvent.change(screen.getByLabelText("Commit SHA"), { target: { value: commit } });
  const mode = screen.getByLabelText("Analysis input");
  fireEvent.change(mode, { target: { value: "code" } });
  await screen.findByRole("option", { name: /graphcodebert_code/ });
  expect(screen.queryByRole("option", { name: /codebert_message/ })).toBeNull();
  const candidate = screen.getByLabelText("Model candidate");
  expect(candidate).toHaveValue("");
  fireEvent.change(candidate, { target: { value: selection.candidate } });
  fireEvent.change(mode, { target: { value: "message" } });
  expect(candidate).toHaveValue("");
  fireEvent.change(mode, { target: { value: "code" } });
  fireEvent.change(candidate, { target: { value: selection.candidate } });
  fireEvent.click(screen.getByRole("button", { name: "Request scan" }));
  await waitFor(() => expect(fetch.mock.calls.some(([, options]) => options.method === "POST")).toBe(true));
  const post = fetch.mock.calls.find(([, options]) => options.method === "POST")!;
  expect(JSON.parse(String(post[1].body))).toEqual({
    repository_id: "repo", commit_sha: commit, trigger_type: "manual", model: selection,
  });
});

it("shows a bound request with unavailable inference and no fabricated result", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    id: "job", repository_id: "repo", commit_sha: commit, status: "pending",
    created_at: "2026-12-27T00:00:00Z", trigger_type: "manual",
    binding: {
      ...selection, input_sha256: "a".repeat(64), detected_languages: ["Python"],
      compatibility: "insufficient_evidence", development_profile: "H.2",
      state: "awaiting_eligible_executor",
    },
  })));
  show(<ScanDetail id="job" />);
  expect(await screen.findByText(/graphcodebert_code/)).toBeVisible();
  expect(screen.getByText("Insufficient language evidence")).toBeVisible();
  expect(screen.getByText(/inference disabled/i)).toBeVisible();
  expect(screen.getByText("Awaiting eligible executor")).toBeVisible();
  expect(screen.getByText("No analysis results")).toBeVisible();
});
