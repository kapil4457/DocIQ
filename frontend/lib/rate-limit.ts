/** Rate-limit (HTTP 429) handling shared by apiFetch and the SSE path. */

export class RateLimitError extends Error {
  /** Seconds until the caller may retry (from the Retry-After header). */
  readonly retryAfterSeconds: number;

  constructor(message: string, retryAfterSeconds: number) {
    super(message);
    this.name = "RateLimitError";
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

/** Emitted as a window CustomEvent so one banner component can serve every
 * page — neither apiFetch nor chat.ts needs a React context. */
export const RATE_LIMIT_EVENT = "docusama:rate-limit";

export function notifyRateLimit(retryAfterSeconds: number, scope: string) {
  if (typeof window === "undefined") return;
  window.dispatchEvent(
    new CustomEvent(RATE_LIMIT_EVENT, { detail: { retryAfterSeconds, scope } })
  );
}

export function parseRetryAfter(res: Response): number {
  const raw = res.headers.get("retry-after");
  const seconds = raw ? Number(raw) : NaN;
  return Number.isFinite(seconds) && seconds > 0 ? seconds : 60;
}
