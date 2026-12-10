import { NextRequest, NextResponse } from "next/server";
import * as oidc from "openid-client";
import {
  identityProvider,
  unseal,
  establish,
  cookieOptions,
  TRANSACTION_COOKIE,
  SESSION_COOKIE,
} from "@/lib/server/auth";
import { configuration } from "@/lib/server/config";
export async function GET(request: NextRequest) {
  const origin = configuration().APP_ORIGIN;
  try {
    const value = request.cookies.get(TRANSACTION_COOKIE)?.value;
    if (!value) throw new Error("Missing transaction");
    const check = await unseal(value);
    if (
      typeof check.verifier !== "string" ||
      typeof check.state !== "string" ||
      typeof check.nonce !== "string"
    )
      throw new Error("Invalid transaction");
    const tokens = await oidc.authorizationCodeGrant(
      await identityProvider(),
      new URL(origin + "/api/auth/callback" + request.nextUrl.search),
      {
        pkceCodeVerifier: check.verifier,
        expectedState: check.state,
        expectedNonce: check.nonce,
        idTokenExpected: true,
      },
    );
    const id = await establish(tokens);
    const response = NextResponse.redirect(new URL("/overview", origin));
    response.cookies.set(SESSION_COOKIE, id, {
      ...cookieOptions(),
      maxAge: 8 * 3600,
    });
    response.cookies.delete(TRANSACTION_COOKIE);
    return response;
  } catch {
    const response = NextResponse.redirect(
      new URL("/login?reason=callback", origin),
    );
    response.cookies.delete(TRANSACTION_COOKIE);
    return response;
  }
}
