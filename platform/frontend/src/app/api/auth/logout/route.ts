import { NextResponse } from "next/server";
import {
  endSession,
  SESSION_COOKIE,
  TRANSACTION_COOKIE,
} from "@/lib/server/auth";
import { configuration, requireSameOrigin } from "@/lib/server/config";
export async function POST(request: Request) {
  try {
    requireSameOrigin(request);
  } catch {
    return NextResponse.json(
      { error: { message: "Request origin rejected" } },
      { status: 403 },
    );
  }
  const c = configuration();
  try {
    await endSession();
  } catch {
    /* local cookie is still invalidated */
  }
  const logout = new URL(c.OIDC_ISSUER + "/protocol/openid-connect/logout");
  logout.searchParams.set("client_id", c.OIDC_CLIENT_ID);
  logout.searchParams.set("post_logout_redirect_uri", c.APP_ORIGIN + "/login");
  const response = NextResponse.json(
    { logoutUrl: logout.toString() },
    { headers: { "Cache-Control": "no-store" } },
  );
  response.cookies.delete(SESSION_COOKIE);
  response.cookies.delete(TRANSACTION_COOKIE);
  return response;
}
