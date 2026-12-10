"use client";
import {
  ArrowLeft,
  ArrowRight,
  CircleAlert,
  Inbox,
  ArrowUpRight,
} from "lucide-react";
import Link from "next/link";
import { Button } from "./ui/button";
export function Status({
  children,
  tone = "neutral",
}: {
  children: React.ReactNode;
  tone?: "neutral" | "good" | "warning" | "danger";
}) {
  return (
    <span className={`status status-${tone}`}>
      <i />
      {children}
    </span>
  );
}
export function PageHeading({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="page-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
export function Empty({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Inbox size={24} />
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}
export function ErrorState({
  error,
  retry,
}: {
  error: Error;
  retry?: () => void;
}) {
  return (
    <div role="alert" className="error-state">
      <CircleAlert size={18} />
      <div>
        <strong>We couldn&apos;t load this view</strong>
        <p>{error.message}</p>
        {retry && (
          <Button variant="secondary" size="sm" onClick={retry}>
            Try again
          </Button>
        )}
      </div>
    </div>
  );
}
export function Loading() {
  return (
    <div className="skeleton-stack" aria-busy="true" aria-label="Loading">
      <div className="skeleton" />
      <div className="skeleton" />
      <div className="skeleton" />
    </div>
  );
}
export function ExecutionNotice() {
  return (
    <div className="notice">
      <span className="notice-symbol">i</span>
      <div>
        <strong>Scan execution is not enabled</strong>
        <p>
          You can register a request, inspect its details, or cancel it. No
          model analysis, risk scores, or findings will be produced.
        </p>
      </div>
      <span className="tag">Foundation phase</span>
    </div>
  );
}
export function Pagination({
  offset,
  count,
  total,
  onPage,
}: {
  offset: number;
  count: number;
  total?: number;
  onPage: (offset: number) => void;
}) {
  return (
    <div className="pagination">
      <span>
        {count ? `${offset + 1}–${offset + count}` : "0 records"}
        {total !== undefined ? ` of ${total}` : " shown"}
      </span>
      <div>
        <Button
          variant="ghost"
          size="sm"
          disabled={!offset}
          onClick={() => onPage(Math.max(0, offset - 20))}
        >
          <ArrowLeft size={14} />
          Previous
        </Button>
        <Button
          variant="ghost"
          size="sm"
          disabled={total !== undefined ? offset + count >= total : count < 20}
          onClick={() => onPage(offset + 20)}
        >
          Next
          <ArrowRight size={14} />
        </Button>
      </div>
    </div>
  );
}
export function Back({
  href,
  children,
}: {
  href: string;
  children: React.ReactNode;
}) {
  return (
    <Link className="back-link" href={href}>
      <ArrowLeft size={14} />
      {children}
    </Link>
  );
}
export function DateText({ value }: { value?: string | null }) {
  return (
    <span>
      {value
        ? new Intl.DateTimeFormat("en", {
            month: "short",
            day: "numeric",
            year: "numeric",
          }).format(new Date(value))
        : "Not started"}
    </span>
  );
}
export function DetailList({
  items,
}: {
  items: Array<[string, React.ReactNode]>;
}) {
  return (
    <dl className="details">
      {items.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value ?? "Not recorded"}</dd>
        </div>
      ))}
    </dl>
  );
}
export function External({
  href,
  children,
}: {
  href: string;
  children: React.ReactNode;
}) {
  return (
    <a
      className="text-link"
      href={href}
      target="_blank"
      rel="noopener noreferrer"
    >
      {children}
      <ArrowUpRight size={13} />
    </a>
  );
}
