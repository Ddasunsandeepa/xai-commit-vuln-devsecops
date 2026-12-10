"use client";
import Link from "next/link";
import { useQueryClient } from "@tanstack/react-query";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  Building2,
  Users,
  GitBranch,
  ScanLine,
  Boxes,
  Settings,
  Fingerprint,
  Sparkles,
  Workflow,
  ShieldCheck,
  ChevronsUpDown,
  ChevronRight,
  Menu,
  X,
  LogOut,
  LockKeyhole,
  SunMoon,
} from "lucide-react";
import { useWorkspace } from "./providers";
import { Button } from "./ui/button";
const navigation = [
  { label: "Overview", href: "/overview", icon: LayoutDashboard },
  { label: "Organizations", href: "/organizations", icon: Building2 },
  { label: "Members", href: "/members", icon: Users },
  { label: "Repositories", href: "/repositories", icon: GitBranch },
  { label: "Scan jobs", href: "/scans", icon: ScanLine },
  { label: "Model registry", href: "/models", icon: Boxes },
];
export function Shell({ children }: { children: React.ReactNode }) {
  const queryClient = useQueryClient();
  const path = usePathname();
  const workspace = useWorkspace();
  const [open, setOpen] = useState(false);
  const [logoutError, setLogoutError] = useState(false);
  const [light, setLight] = useState(false);
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const sidebar = document.querySelector<HTMLElement>(".sidebar");
    const focusables = () =>
      Array.from(
        sidebar?.querySelectorAll<HTMLElement>("a, button, select") ?? [],
      ).filter((element) => !element.hasAttribute("disabled"));
    focusables()[0]?.focus();
    const keyboard = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
      if (event.key === "Tab") {
        const elements = focusables();
        const first = elements[0];
        const last = elements.at(-1);
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    document.addEventListener("keydown", keyboard);
    return () => {
      document.removeEventListener("keydown", keyboard);
      previous?.focus();
    };
  }, [open]);
  const active = navigation.find((n) => path.startsWith(n.href));
  return (
    <div className="console" data-theme={light ? "light" : "dark"}>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      {open && (
        <button
          className="mobile-shade"
          aria-label="Close navigation"
          onClick={() => setOpen(false)}
        />
      )}
      <aside
        className={`sidebar ${open ? "sidebar-open" : ""}`}
        role={open ? "dialog" : undefined}
        aria-modal={open ? true : undefined}
        aria-label={open ? "Workspace navigation" : undefined}
      >
        <Link href="/overview" className="brand">
          <span className="brand-mark">
            <ShieldCheck size={21} />
          </span>
          <span>
            VulnIntel<span className="brand-ai"> AI</span>
          </span>
          <span className="edition">RESEARCH</span>
        </Link>
        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace-select">
          <span className="workspace-monogram">
            {workspace.organization?.name.slice(0, 1).toUpperCase() ?? "—"}
          </span>
          <label className="sr-only" htmlFor="workspace">
            Select organization
          </label>
          <select
            id="workspace"
            value={workspace.organization?.id ?? ""}
            onChange={(e) => void workspace.select(e.target.value)}
            disabled={!workspace.organizations.length}
          >
            <option value="" disabled>
              Select organization
            </option>
            {workspace.organizations.map((o) => (
              <option key={o.id} value={o.id}>
                {o.name}
              </option>
            ))}
          </select>
          <ChevronsUpDown size={14} />
        </div>
        <nav aria-label="Main navigation">
          <div className="nav-label">WORKSPACE</div>
          {navigation.map((n) => (
            <Link
              key={n.href}
              href={n.href}
              aria-current={path.startsWith(n.href) ? "page" : undefined}
              onClick={() => setOpen(false)}
            >
              <n.icon size={17} />
              {n.label}
              {path.startsWith(n.href) && <span className="nav-active-dot" />}
            </Link>
          ))}
          <div className="nav-label nav-label-spaced">INTELLIGENCE</div>
          {[
            ["Findings", Fingerprint],
            ["Explainability", ShieldCheck],
            ["AI investigation", Sparkles],
            ["CI/CD integrations", Workflow],
          ].map(([label, Icon]) => {
            const Glyph = Icon as typeof Fingerprint;
            return (
              <div
                className="nav-unavailable"
                key={String(label)}
                title="Planned; not implemented"
              >
                <Glyph size={17} />
                <span>{String(label)}</span>
                <span className="planned">Planned</span>
              </div>
            );
          })}
        </nav>
        <div className="sidebar-bottom">
          <div className="boundary-note">
            <LockKeyhole size={15} />
            <div>
              <strong>Research boundary protected</strong>
              <p>Independent test data stays sealed.</p>
            </div>
          </div>
          <Link
            className={
              path === "/settings" ? "settings-link active" : "settings-link"
            }
            href="/settings"
          >
            <Settings size={17} />
            Settings
            <ChevronRight size={14} />
          </Link>
          <form
            onSubmit={async (event) => {
              event.preventDefault();
              setLogoutError(false);
              try {
                const response = await fetch("/api/auth/logout", {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: "{}",
                });
                if (!response.ok) throw Error();
                const data = await response.json();
                queryClient.clear();
                window.location.assign(data.logoutUrl);
              } catch {
                setLogoutError(true);
              }
            }}
          >
            <Button variant="ghost" className="logout-button">
              <LogOut size={16} />
              Sign out
            </Button>
          </form>
          {logoutError && (
            <p role="alert" className="field-error">
              Sign-out failed. Please try again.
            </p>
          )}
        </div>
      </aside>
      <div className="main-wrap" inert={open || undefined}>
        <header className="topbar">
          <div>
            <button
              className="icon-button mobile-menu"
              onClick={() => setOpen(!open)}
              aria-label={open ? "Close navigation" : "Open navigation"}
            >
              {open ? <X size={20} /> : <Menu size={20} />}
            </button>
            <span className="topbar-workspace">
              {workspace.organization?.name ?? "Your workspace"}
            </span>
            <ChevronRight size={13} />
            <span>{active?.label ?? "Settings"}</span>
          </div>
          <div className="topbar-right">
            <span className="environment">
              <i />
              Development
            </span>
            <button
              className="icon-button"
              aria-label="Toggle color theme"
              onClick={() => {
                const next = !light;
                setLight(next);
                document.documentElement.dataset.theme = next
                  ? "light"
                  : "dark";
              }}
            >
              <SunMoon size={17} />
            </button>
            <span className="avatar" title="Authenticated account">
              <ShieldCheck size={16} />
            </span>
          </div>
        </header>
        <main id="main">{children}</main>
        <footer>
          <span>
            VulnIntel AI <span className="footer-dot">/</span> Research platform
          </span>
          <span>Commit intelligence. Explicit limitations.</span>
        </footer>
      </div>
    </div>
  );
}
