import "server-only";
import * as oidc from "openid-client";
import { createClient } from "redis";
import { cookies } from "next/headers";
import { randomBytes, createHash } from "node:crypto";
import { EncryptJWT, jwtDecrypt } from "jose";
import { configuration } from "./config";
export const SESSION_COOKIE = "vulnintel-session";
export const TRANSACTION_COOKIE = "vulnintel-oidc";
type Session = {
  accessToken: string;
  refreshToken?: string;
  accessExpires: number;
  hardExpires: number;
  profile: { name: string; email: string };
};
let redisPromise: ReturnType<typeof connect> | undefined;
async function connect() {
  const r = createClient({
    url: configuration().REDIS_URL,
    socket: { connectTimeout: 3000, reconnectStrategy: false },
  });
  r.on("error", () => {});
  await r.connect();
  return r;
}
export async function store() {
  if (!redisPromise)
    redisPromise = connect().catch((error) => {
      redisPromise = undefined;
      throw error;
    });
  return redisPromise;
}
let provider: Promise<oidc.Configuration> | undefined;
export async function identityProvider() {
  const c = configuration();
  if (!provider)
    provider = oidc
      .discovery(
        new URL(c.OIDC_ISSUER),
        c.OIDC_CLIENT_ID,
        { token_endpoint_auth_method: "none" },
        oidc.None(),
        {
          timeout: 8,
          execute: c.OIDC_ISSUER.startsWith("http:")
            ? [oidc.allowInsecureRequests, oidc.enableNonRepudiationChecks]
            : [oidc.enableNonRepudiationChecks],
        },
      )
      .then((config) => {
        const issuer = new URL(c.OIDC_ISSUER);
        for (const value of [
          config.serverMetadata().authorization_endpoint,
          config.serverMetadata().token_endpoint,
          config.serverMetadata().jwks_uri,
        ]) {
          if (!value || new URL(value).origin !== issuer.origin)
            throw new Error("Unexpected identity endpoint");
        }
        return config;
      })
      .catch((error) => {
        provider = undefined;
        throw error;
      });
  return provider;
}
const key = () =>
  new Uint8Array(
    createHash("sha256").update(configuration().SESSION_SECRET).digest(),
  );
export const cookieOptions = () => ({
  httpOnly: true,
  secure: new URL(configuration().APP_ORIGIN).protocol === "https:",
  sameSite: "lax" as const,
  path: "/",
});
export async function seal(value: Record<string, string>) {
  return new EncryptJWT(value)
    .setProtectedHeader({ alg: "dir", enc: "A256GCM" })
    .setIssuedAt()
    .setExpirationTime("5m")
    .encrypt(key());
}
export async function unseal(value: string) {
  return (
    await jwtDecrypt(value, key(), {
      keyManagementAlgorithms: ["dir"],
      contentEncryptionAlgorithms: ["A256GCM"],
    })
  ).payload;
}
function sessionKey(id: string) {
  if (!/^[a-f0-9]{64}$/.test(id)) throw new Error("Invalid session");
  return "vulnintel:web:" + createHash("sha256").update(id).digest("hex");
}
export async function establish(
  tokens: oidc.TokenEndpointResponse & oidc.TokenEndpointResponseHelpers,
) {
  const id = randomBytes(32).toString("hex");
  const claims = tokens.claims();
  const s: Session = {
    accessToken: tokens.access_token,
    refreshToken: tokens.refresh_token,
    accessExpires: Date.now() + (tokens.expires_in ?? 300) * 1000,
    hardExpires: Date.now() + 8 * 3600 * 1000,
    profile: {
      name: typeof claims?.name === "string" ? claims.name : "Account",
      email: typeof claims?.email === "string" ? claims.email : "",
    },
  };
  await (
    await store()
  ).set(sessionKey(id), JSON.stringify(s), { EX: 8 * 3600 });
  return id;
}
export async function session() {
  const id = (await cookies()).get(SESSION_COOKIE)?.value;
  if (!id || !/^[a-f0-9]{64}$/.test(id)) return null;
  const r = await store();
  const name = sessionKey(id);
  const raw = await r.get(name);
  if (!raw) return null;
  let s: Session = JSON.parse(raw);
  if (s.hardExpires <= Date.now()) {
    await r.del(name);
    return null;
  }
  if (s.accessExpires < Date.now() + 30000) {
    if (!s.refreshToken) {
      await r.del(name);
      return null;
    }
    const lock = name + ":refresh";
    const lease = randomBytes(16).toString("hex");
    if (!(await r.set(lock, lease, { NX: true, EX: 12 })))
      throw new Error("Session refresh in progress");
    try {
      const latest = await r.get(name);
      if (!latest) return null;
      s = JSON.parse(latest);
      if (s.accessExpires < Date.now() + 30000) {
        const tokens = await oidc.refreshTokenGrant(
          await identityProvider(),
          s.refreshToken!,
        );
        s = {
          ...s,
          accessToken: tokens.access_token,
          refreshToken: tokens.refresh_token ?? s.refreshToken,
          accessExpires: Date.now() + (tokens.expires_in ?? 300) * 1000,
        };
        await r.set(name, JSON.stringify(s), {
          EX: Math.max(1, Math.floor((s.hardExpires - Date.now()) / 1000)),
        });
      }
    } catch {
      await r.del(name);
      return null;
    } finally {
      await r.eval(
        "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end",
        { keys: [lock], arguments: [lease] },
      );
    }
  }
  return s;
}
export async function endSession() {
  const id = (await cookies()).get(SESSION_COOKIE)?.value;
  if (id && /^[a-f0-9]{64}$/.test(id))
    await (await store()).del(sessionKey(id));
}
