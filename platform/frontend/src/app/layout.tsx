import type { Metadata } from "next";
import { headers } from "next/headers";
import "./globals.css";
export const metadata: Metadata = {
  title: { default: "VulnIntel AI", template: "%s / VulnIntel AI" },
  description:
    "Commit-level vulnerability intelligence workspace. Research-grade evidence, explicit limitations.",
};
export default async function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  await headers();
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
