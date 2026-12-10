import { NextRequest, NextResponse } from "next/server";
import { session } from "@/lib/server/auth";
import { configuration, requireSameOrigin } from "@/lib/server/config";
import { allowedPath } from "@/lib/server/proxy-policy";
async function forward(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> },
) {
  const path = "/" + (await context.params).path.join("/");
  if (!allowedPath(path, request.method))
    return NextResponse.json(
      { error: { message: "Route unavailable" } },
      { status: 404 },
    );
  try {
    if (request.method === "POST") {
      try {
        requireSameOrigin(request);
      } catch {
        return NextResponse.json(
          { error: { message: "Request origin rejected" } },
          { status: 403 },
        );
      }
    }
    const s = await session();
    if (!s)
      return NextResponse.json(
        { error: { message: "Sign in to continue" } },
        { status: 401 },
      );
    const url = new URL(configuration().API_BASE_URL + path);
    for (const [key, value] of request.nextUrl.searchParams) {
      if (!["limit", "offset"].includes(key) || !/^\d{1,7}$/.test(value))
        return NextResponse.json(
          { error: { message: "Invalid pagination" } },
          { status: 422 },
        );
      url.searchParams.set(key, value);
    }
    let body: string | undefined;
    if (request.method === "POST") {
      if (Number(request.headers.get("content-length") ?? 0) > 65536)
        return NextResponse.json(
          { error: { message: "Request too large" } },
          { status: 413 },
        );
      const reader = request.body?.getReader();
      const chunks: Uint8Array[] = [];
      let length = 0;
      if (reader) {
        for (;;) {
          const next = await reader.read();
          if (next.done) break;
          length += next.value.length;
          if (length > 65536) {
            await reader.cancel();
            return NextResponse.json(
              { error: { message: "Request too large" } },
              { status: 413 },
            );
          }
          chunks.push(next.value);
        }
      }
      body = chunks.length ? Buffer.concat(chunks).toString("utf8") : undefined;
      if (body) {
        try {
          JSON.parse(body);
        } catch {
          return NextResponse.json(
            { error: { message: "Invalid JSON" } },
            { status: 422 },
          );
        }
      }
    }
    const response = await fetch(url, {
      method: request.method,
      headers: {
        Authorization: "Bearer " + s.accessToken,
        "Content-Type": "application/json",
      },
      body,
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(10000),
    });
    const data = await response.json();
    return NextResponse.json(data, {
      status: response.status,
      headers: { "Cache-Control": "no-store" },
    });
  } catch {
    return NextResponse.json(
      { error: { message: "Service unavailable. Please try again." } },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }
}
export { forward as GET, forward as POST };
