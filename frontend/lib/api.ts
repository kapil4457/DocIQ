import { getUser, setUser } from "./auth";
import { notifyRateLimit, parseRetryAfter, RateLimitError } from "./rate-limit";

/** Dispatched when the backend refuses a call because the user's monthly AI
 * credits are exhausted (402). The credits banner listens for this. */
export const CREDITS_EXHAUSTED_EVENT = "docusama:credits-exhausted";

function notifyCreditsExhausted() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent(CREDITS_EXHAUSTED_EVENT));
  }
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

let refreshPromise: Promise<boolean> | null = null;

async function tryRefreshToken(): Promise<boolean> {
  const current = getUser();
  if (!current?.refreshToken) return false;

  if (!refreshPromise) {
    refreshPromise = fetch(`${API_BASE}/user/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refreshToken: current.refreshToken }),
    })
      .then(async (res) => {
        if (!res.ok) return false;
        const data = await res.json();
        setUser({
          ...current,
          accessToken: data.accessToken,
          refreshToken: data.refreshToken,
          passwordChangeRequired:
            data.passwordChangeRequired ?? current.passwordChangeRequired,
        });
        return true;
      })
      .catch(() => false)
      .finally(() => {
        refreshPromise = null;
      });
  }
  return refreshPromise;
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const execute = async (): Promise<Response> => {
    const current = getUser();
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...(init?.headers as Record<string, string> | undefined),
    };
    if (current?.accessToken) {
      headers.Authorization = `Bearer ${current.accessToken}`;
    }
    return fetch(`${API_BASE}${path}`, { ...init, headers });
  };

  let res = await execute();

  if (res.status === 401 && (await tryRefreshToken())) {
    res = await execute();
  }

  // Temporary-password accounts are confined to the change-password flow
  // by the backend; bounce the browser there instead of surfacing a 403.
  if (
    res.status === 403 &&
    typeof window !== "undefined" &&
    !path.startsWith("/user/change-password") &&
    !path.startsWith("/user/logout")
  ) {
    try {
      const probe = (await res.clone().json()) as { detail?: unknown };
      if (
        typeof probe?.detail === "string" &&
        probe.detail.includes("temporary password")
      ) {
        // Full navigation: this lib has no router, and a hard load drops
        // any half-rendered app state behind the forced-change gate.
        // eslint-disable-next-line @next/next/no-location-assign-relative-destination
        window.location.href = "/change-password";
      }
    } catch {
      // Non-JSON 403 body: fall through to the normal error handling.
    }
  }

  if (!res.ok) {
    if (res.status === 401) {
      setUser(null);
    }
    if (res.status === 402) {
      let detail = "Monthly AI credits exhausted";
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch {}
      notifyCreditsExhausted();
      throw new Error(detail);
    }
    if (res.status === 429) {
      const retryAfter = parseRetryAfter(res);
      let detail = "Too many requests";
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch {}
      notifyRateLimit(retryAfter, "api");
      throw new RateLimitError(detail, retryAfter);
    }
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (body?.detail) detail = JSON.stringify(body.detail);
    } catch {
      // non-JSON error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}
