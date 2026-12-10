import { NextResponse } from "next/server";
import * as oidc from "openid-client";
import {
  identityProvider,
  seal,
  cookieOptions,
  TRANSACTION_COOKIE,
} from "@/lib/server/auth";
import { configuration } from "@/lib/server/config";
export async function GET() {
  try {
    const c = configuration();
    const verifier = oidc.randomPKCECodeVerifier();
    const state = oidc.randomState();
    const nonce = oidc.randomNonce();
    const url = oidc.buildAuthorizationUrl(await identityProvider(), {
      redirect_uri: c.APP_ORIGIN + "/api/auth/callback",
      response_type: "code",
      scope: "openid profile email",
      state,
      nonce,
      code_challenge: await oidc.calculatePKCECodeChallenge(verifier),
      code_challenge_method: "S256",
    });
    const response = NextResponse.redirect(url);
    response.cookies.set(
      TRANSACTION_COOKIE,
      await seal({ verifier, state, nonce }),
      { ...cookieOptions(), maxAge: 300 },
    );
    return response;
  } catch {
    return NextResponse.redirect(
      new URL("/login?reason=unavailable", configuration().APP_ORIGIN),
    );
  }
}
