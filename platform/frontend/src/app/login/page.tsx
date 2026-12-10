import {
  ShieldCheck,
  ArrowRight,
  GitBranch,
  ScanLine,
  Boxes,
  LockKeyhole,
} from "lucide-react";
import { Button } from "@/components/ui/button";
export default async function Login({
  searchParams,
}: {
  searchParams: Promise<{ reason?: string }>;
}) {
  const { reason } = await searchParams;
  return (
    <main className="login-page">
      <section className="login-story">
        <div className="login-brand">
          <span className="brand-mark">
            <ShieldCheck size={24} />
          </span>
          VulnIntel AI
        </div>
        <div className="login-intro">
          <div className="eyebrow">VULNERABILITY INTELLIGENCE</div>
          <h1>
            Every change.
            <br />A clearer picture.
          </h1>
          <p>
            A considered workspace for commit-level security research. Bring
            repositories, analysis requests, and model evidence into one place.
          </p>
          <div className="login-features">
            <div>
              <GitBranch size={18} />
              <span>Organization-scoped repositories</span>
            </div>
            <div>
              <ScanLine size={18} />
              <span>Traceable analysis requests</span>
            </div>
            <div>
              <Boxes size={18} />
              <span>Transparent model readiness</span>
            </div>
          </div>
        </div>
        <div className="login-footer">
          BUILT FOR DEVSECOPS <span>RESEARCH EDITION / 0.5</span>
        </div>
      </section>
      <section className="login-form-area">
        <div className="login-card">
          <span className="login-kicker">YOUR SECURITY WORKSPACE</span>
          <h2>Welcome back.</h2>
          <p>
            Continue with your organization&apos;s identity provider to access
            VulnIntel AI.
          </p>
          {reason && (
            <div className="error-state" role="alert">
              {reason === "expired"
                ? "Your session has ended. Sign in to continue."
                : reason === "unavailable"
                  ? "The identity or session service is unavailable. Check that local services are running, then try again."
                  : "Sign-in could not be completed. Please try again."}
            </div>
          )}
          <Button asChild className="login-button">
            <a href="/api/auth/login">
              Continue with Keycloak
              <ArrowRight size={17} />
            </a>
          </Button>
          <div className="login-secure">
            <LockKeyhole size={14} />
            Secure organization sign-in
          </div>
          <div className="login-divider" />
          <p className="login-small">
            Access is governed by your organization membership. Contact your
            workspace owner if you need an invitation.
          </p>
        </div>
        <div className="login-disclaimer">
          Research platform <span>·</span> Model execution is not enabled
        </div>
      </section>
    </main>
  );
}
