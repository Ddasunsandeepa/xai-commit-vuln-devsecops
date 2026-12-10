"use client";
import { createContext, useContext, useEffect, useState } from "react";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { ApiError, endpoints, type Role } from "@/lib/api";
import type { MembershipOut, OrganizationOut } from "@/lib/api-types";
export async function switchTenant(client: QueryClient, select: () => void) {
  await client.cancelQueries({ queryKey: ["tenant"] });
  client.removeQueries({ queryKey: ["tenant"] });
  select();
}
const Workspace = createContext<{
  organization?: OrganizationOut;
  organizations: OrganizationOut[];
  role?: Role;
  memberships: MembershipOut[];
  select: (id: string) => Promise<void>;
  loading: boolean;
  error: Error | null;
}>({
  organizations: [],
  memberships: [],
  select: async () => {},
  loading: true,
  error: null,
});
export function useWorkspace() {
  return useContext(Workspace);
}
function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const client = useQueryClient();
  const router = useRouter();
  const [selected, setSelected] = useState("");
  const organizations = useQuery({
    queryKey: ["organizations"],
    queryFn: async () => {
      const all: OrganizationOut[] = [];
      for (let offset = 0; offset < 10000; offset += 100) {
        const page = await endpoints.organizations(offset, 100);
        all.push(...page);
        if (page.length < 100) return all;
      }
      throw new Error("Too many organizations to load");
    },
  });
  const memberships = useQuery({
    queryKey: ["my-memberships"],
    queryFn: async () => {
      const all: MembershipOut[] = [];
      for (let offset = 0; offset < 10000; offset += 100) {
        const page = await endpoints.memberships(offset);
        all.push(...page);
        if (page.length < 100) return all;
      }
      throw new Error("Too many memberships to load");
    },
  });
  const organization =
    organizations.data?.find((o) => o.id === selected) ??
    organizations.data?.[0];
  const membership = memberships.data?.find(
    (m) => m.organization_id === organization?.id,
  );
  useEffect(() => {
    const expired = () => {
      client.clear();
      setSelected("");
      router.replace("/login?reason=expired");
      router.refresh();
    };
    window.addEventListener("session-expired", expired);
    return () => window.removeEventListener("session-expired", expired);
  }, [client, router]);
  const session = useQuery({
    queryKey: ["session"],
    queryFn: async () => {
      const response = await fetch("/api/session", { cache: "no-store" });
      if (!response.ok) throw new ApiError(response.status);
      const value = await response.json();
      if (!value.authenticated)
        window.dispatchEvent(new Event("session-expired"));
      return value;
    },
    refetchInterval: 60000,
  });
  const error = organizations.error ?? memberships.error ?? session.error;
  return (
    <Workspace.Provider
      value={{
        organization,
        organizations: organizations.data ?? [],
        role: membership?.role as Role | undefined,
        memberships: memberships.data ?? [],
        select: (id) =>
          switchTenant(client, () => {
            setSelected(id);
            router.push("/overview");
          }),
        loading: organizations.isPending || memberships.isPending,
        error,
      }}
    >
      {children}
    </Workspace.Provider>
  );
}
export function Providers({ children }: { children: React.ReactNode }) {
  const [client] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 30000,
            retry: (count, error) =>
              error instanceof ApiError
                ? error.status === 503 && count < 1
                : count < 1,
            refetchOnWindowFocus: false,
          },
        },
      }),
  );
  return (
    <QueryClientProvider client={client}>
      <WorkspaceProvider>{children}</WorkspaceProvider>
    </QueryClientProvider>
  );
}
