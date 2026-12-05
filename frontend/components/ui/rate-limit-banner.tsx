"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Timer, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { RATE_LIMIT_EVENT } from "@/lib/rate-limit";

/**
 * Global rate-limit banner. Mounted once in the root layout; any 429 from
 * apiFetch or the SSE stream dispatches RATE_LIMIT_EVENT and this banner
 * pops up with a live countdown until the caller may retry. Auto-dismisses
 * when the countdown expires; consecutive events restart the countdown.
 */
export function RateLimitBanner() {
  const [visible, setVisible] = useState(false);
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [scope, setScope] = useState<string>("");
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    const stopTimer = () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };

    const onRateLimit = (event: Event) => {
      const detail = (event as CustomEvent).detail as
        | { retryAfterSeconds?: number; scope?: string }
        | undefined;
      const retryAfter = Math.max(1, Math.ceil(detail?.retryAfterSeconds ?? 60));
      setScope(detail?.scope ?? "");
      setSecondsLeft(retryAfter);
      setVisible(true);
      stopTimer();
      timerRef.current = setInterval(() => {
        setSecondsLeft((s) => {
          if (s <= 1) {
            stopTimer();
            setVisible(false);
            return 0;
          }
          return s - 1;
        });
      }, 1000);
    };

    window.addEventListener(RATE_LIMIT_EVENT, onRateLimit);
    return () => {
      window.removeEventListener(RATE_LIMIT_EVENT, onRateLimit);
      stopTimer();
    };
  }, []);

  if (!visible || typeof document === "undefined") return null;

  const scopeText =
    scope === "chat"
      ? "Chat is temporarily paused"
      : "You're moving too fast";

  return createPortal(
    <div
      role="alert"
      className={cn(
        "fixed inset-x-0 top-0 z-[100] flex justify-center px-4 pt-3 pointer-events-none"
      )}
    >
      <div
        className={cn(
          "pointer-events-auto flex items-center gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-2.5 shadow-md",
          "dark:border-amber-700/60 dark:bg-amber-950 dark:text-amber-100"
        )}
      >
        <Timer className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
        <p className="text-sm">
          <span className="font-medium">{scopeText}.</span>{" "}
          Please try again in{" "}
          <span className="font-semibold tabular-nums">{secondsLeft}s</span>.
        </p>
        <button
          type="button"
          aria-label="Dismiss"
          onClick={() => setVisible(false)}
          className="ml-1 rounded p-0.5 text-amber-600 hover:bg-amber-100 dark:text-amber-400 dark:hover:bg-amber-900/50"
        >
          <X className="h-4 w-4" aria-hidden />
        </button>
      </div>
    </div>,
    document.body
  );
}
