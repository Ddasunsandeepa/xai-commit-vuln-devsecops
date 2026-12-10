import { redirect } from "next/navigation";
import { session } from "@/lib/server/auth";
import { Providers } from "@/components/providers";
import { Shell } from "@/components/shell";
export default async function ConsoleLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  let authenticated = false;
  try {
    authenticated = Boolean(await session());
  } catch {
    redirect("/login?reason=unavailable");
  }
  if (!authenticated) redirect("/login");
  return (
    <Providers>
      <Shell>{children}</Shell>
    </Providers>
  );
}
