import "server-only";
import { z } from "zod";
const schema = z.object({
  DEPLOYMENT_ENV: z.enum(["development", "production"]),
  APP_ORIGIN: z.url(),
  API_BASE_URL: z.url(),
  OIDC_ISSUER: z.url(),
  OIDC_CLIENT_ID: z.string().min(1),
  SESSION_SECRET: z
    .string()
    .min(32)
    .refine((v) => !v.startsWith("replace-")),
  REDIS_URL: z.url(),
  ALLOW_LOOPBACK_HTTP: z.enum(["true", "false"]).default("false"),
});
export function configuration() {
  const c = schema.parse(process.env);
  const production = c.DEPLOYMENT_ENV === "production";
  if (
    production &&
    (c.ALLOW_LOOPBACK_HTTP === "true" || !c.REDIS_URL.startsWith("rediss://"))
  )
    throw new Error("Production requires TLS infrastructure");
  for (const value of [c.APP_ORIGIN, c.API_BASE_URL, c.OIDC_ISSUER]) {
    const u = new URL(value);
    const loopback =
      !production &&
      c.ALLOW_LOOPBACK_HTTP === "true" &&
      ["127.0.0.1", "localhost", "[::1]"].includes(u.hostname);
    if (
      u.username ||
      u.password ||
      u.search ||
      u.hash ||
      (u.protocol !== "https:" && !(loopback && u.protocol === "http:"))
    )
      throw new Error("Invalid trusted origin");
    // Production builds can be verified locally; deployment must use HTTPS.
    if (
      production &&
      c.ALLOW_LOOPBACK_HTTP !== "true" &&
      u.protocol !== "https:"
    )
      throw new Error("HTTPS required");
  }
  if (new URL(c.APP_ORIGIN).pathname !== "/")
    throw new Error("APP_ORIGIN must be an origin");
  return c;
}
export function requireSameOrigin(request: Request) {
  if (request.headers.get("origin") !== configuration().APP_ORIGIN)
    throw new Error("Origin rejected");
}
