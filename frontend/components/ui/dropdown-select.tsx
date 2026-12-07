"use client";

import { useEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

export interface DropdownOption {
  value: string;
  label: string;
  hint?: string;
}

/**
 * Styled dropdown (custom listbox) — the native <select> popup can't be
 * styled, so anything user-facing uses this: a button trigger + a
 * floating panel matching the app's cards, with a check on the active
 * option, outside-click close, and Escape support.
 */
export function DropdownSelect({
  value,
  options,
  onChange,
  placeholder = "Select…",
  ariaLabel,
  className,
  align = "left",
}: {
  value: string;
  options: DropdownOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  ariaLabel?: string;
  className?: string;
  align?: "left" | "right";
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const selected = options.find((o) => o.value === value);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div ref={ref} className={cn("relative", className)}>
      <button
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={ariaLabel}
        onClick={() => setOpen((o) => !o)}
        className={cn(
          "flex w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left text-sm shadow-sm transition-colors",
          "focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500",
          open
            ? "border-blue-500 ring-1 ring-blue-500 dark:border-blue-400 dark:ring-blue-400"
            : "border-zinc-300 hover:border-zinc-400 dark:border-zinc-700 dark:hover:border-zinc-600",
          "bg-white dark:bg-zinc-800/50"
        )}
      >
        <span className={cn("truncate", selected ? "text-zinc-900 dark:text-zinc-100" : "text-zinc-400 dark:text-zinc-500")}>
          {selected ? selected.label : placeholder}
        </span>
        <ChevronDown className={cn("size-4 shrink-0 text-zinc-400 transition-transform", open && "rotate-180")} aria-hidden />
      </button>
      {open && (
        <div
          role="listbox"
          className={cn(
            "absolute z-50 mt-1 max-h-64 w-full overflow-y-auto rounded-lg border shadow-lg",
            "border-zinc-200 bg-white shadow-xl dark:border-zinc-700 dark:bg-zinc-800",
            align === "right" ? "right-0" : "left-0"
          )}
        >
          {options.length === 0 && (
            <div className="px-3 py-2.5 text-sm text-zinc-500 dark:text-zinc-400">No options</div>
          )}
          {options.map((o) => {
            const active = o.value === value;
            return (
              <button
                key={o.value}
                type="button"
                role="option"
                aria-selected={active}
                onClick={() => {
                  onChange(o.value);
                  setOpen(false);
                }}
                className={cn(
                  "flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-sm",
                  active
                    ? "bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300"
                    : "text-zinc-700 hover:bg-zinc-50 dark:text-zinc-300 dark:hover:bg-zinc-800"
                )}
              >
                <span className="min-w-0">
                  <span className="block truncate">{o.label}</span>
                  {o.hint && (
                    <span className="block truncate text-[11px] text-zinc-500 dark:text-zinc-400">{o.hint}</span>
                  )}
                </span>
                {active && <Check className="size-4 shrink-0 text-blue-600 dark:text-blue-400" aria-hidden />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
