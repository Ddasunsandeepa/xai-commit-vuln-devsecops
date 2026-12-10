import { NextResponse } from "next/server";
import { session } from "@/lib/server/auth";
export async function GET() {
  try {
    const s = await session();
    return NextResponse.json(
      s
        ? {
            authenticated: true,
            expiresAt: s.accessExpires,
            profile: s.profile,
          }
        : { authenticated: false },
      { headers: { "Cache-Control": "no-store" } },
    );
  } catch {
    return NextResponse.json(
      { error: { message: "Session service unavailable" } },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }
}
