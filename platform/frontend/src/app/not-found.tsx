import Link from "next/link";
export default function NotFound() {
  return (
    <main className="standalone-message">
      <h1>Page not found</h1>
      <p>This address does not point to an available workspace page.</p>
      <Link href="/overview">Return to overview</Link>
    </main>
  );
}
