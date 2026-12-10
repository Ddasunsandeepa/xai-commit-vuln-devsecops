import { ModelDetail } from "@/components/workspace-pages";
export default async function Page({
  params,
}: {
  params: Promise<{ id: string; version: string }>;
}) {
  const { id, version } = await params;
  return <ModelDetail id={id} version={version} />;
}
