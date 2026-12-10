"use client";
export default function ErrorPage({ reset }: { reset: () => void }) {
  return (
    <main className="standalone-message">
      <h1>This view is unavailable</h1>
      <p>
        Please try again. If the problem continues, check that your local
        services are running.
      </p>
      <button className="button button-secondary" onClick={reset}>
        Try again
      </button>
    </main>
  );
}
