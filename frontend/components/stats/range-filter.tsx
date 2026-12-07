"use client";

import { useState } from "react";
import { CalendarDays, ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";

export interface ConsumptionRange {
  from: string;
  to: string;
}

type Preset = "this_month" | "last_month" | "7d" | "30d" | "this_year" | "12m" | "custom";

const PRESETS: { key: Preset; label: string }[] = [
  { key: "this_month", label: "This month" },
  { key: "last_month", label: "Last month" },
  { key: "30d", label: "Last 30 days" },
  { key: "7d", label: "Last 7 days" },
  { key: "this_year", label: "This year" },
  { key: "12m", label: "Last 12 months" },
];

function iso(d: Date): string {
  return d.toISOString();
}

function monthStart(now: Date, offset: number): Date {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + offset, 1));
}

export function presetRange(preset: Preset): ConsumptionRange {
  const now = new Date();
  switch (preset) {
    case "this_month":
      return { from: iso(monthStart(now, 0)), to: iso(now) };
    case "last_month": {
      const start = monthStart(now, -1);
      return { from: iso(start), to: iso(monthStart(now, 0)) };
    }
    case "7d":
      return { from: iso(new Date(now.getTime() - 7 * 86_400_000)), to: iso(now) };
    case "30d":
      return { from: iso(new Date(now.getTime() - 30 * 86_400_000)), to: iso(now) };
    case "this_year":
      return { from: iso(new Date(Date.UTC(now.getUTCFullYear(), 0, 1))), to: iso(now) };
    case "12m":
      // Rolling year: 366 days so leap days are always included and the
      // window stays within the backend's 366-day validation cap.
      return { from: iso(new Date(now.getTime() - 366 * 86_400_000)), to: iso(now) };
    default:
      return { from: iso(monthStart(now, 0)), to: iso(now) };
  }
}

function formatRangeLabel(r: ConsumptionRange): string {
  const opts: Intl.DateTimeFormatOptions = { month: "short", day: "numeric", timeZone: "UTC" };
  const year: Intl.DateTimeFormatOptions = { ...opts, year: "numeric" };
  const from = new Date(r.from);
  const to = new Date(r.to);
  const sameYear = from.getUTCFullYear() === to.getUTCFullYear();
  return `${from.toLocaleDateString("en-US", opts)} – ${to.toLocaleDateString(
    "en-US",
    sameYear ? opts : year
  )}`;
}

export function RangeFilter({
  value,
  onChange,
  align = "right",
}: {
  value: ConsumptionRange;
  onChange: (range: ConsumptionRange, presetLabel: string) => void;
  align?: "left" | "right";
}) {
  const [open, setOpen] = useState(false);
  const [customFrom, setCustomFrom] = useState(value.from.slice(0, 10));
  const [customTo, setCustomTo] = useState(value.to.slice(0, 10));

  const applyPreset = (preset: Preset, label: string) => {
    onChange(presetRange(preset), label);
    setOpen(false);
  };

  const applyCustom = () => {
    if (!customFrom || !customTo) return;
    const from = new Date(`${customFrom}T00:00:00.000Z`);
    const to = new Date(`${customTo}T23:59:59.999Z`);
    if (Number.isNaN(from.getTime()) || Number.isNaN(to.getTime()) || from >= to) return;
    // Mirror the backend's 366-day validation cap so the custom picker can
    // never produce a range the API would reject.
    if (to.getTime() - from.getTime() > 366 * 86_400_000) return;
    onChange({ from: from.toISOString(), to: to.toISOString() }, formatRangeLabel({ from: from.toISOString(), to: to.toISOString() }));
    setOpen(false);
  };

  const customTooLong =
    customFrom !== "" &&
    customTo !== "" &&
    (new Date(`${customTo}T23:59:59.999Z`).getTime() -
      new Date(`${customFrom}T00:00:00.000Z`).getTime() >
      366 * 86_400_000);

  return (
    <div className="relative">
      <Button
        variant="outline"
        size="sm"
        className="cursor-pointer gap-2"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <CalendarDays className="size-4 text-zinc-400" />
        <span className="hidden sm:inline">{formatRangeLabel(value)}</span>
        <ChevronDown className={`size-3.5 text-zinc-400 transition-transform duration-200 ${open ? "rotate-180" : ""}`} />
      </Button>
      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
          <div
            className={`absolute top-full z-50 mt-2 w-64 rounded-xl border border-zinc-200/80 bg-white p-1.5 shadow-xl dark:border-zinc-700 dark:bg-zinc-800 ${
              align === "right" ? "right-0 origin-top-right" : "left-0 origin-top-left"
            } animate-in drop-in duration-200 ease-out-soft`}
          >
            <div className="space-y-0.5">
              {PRESETS.map((p) => {
                const active = formatRangeLabel(presetRange(p.key)) === formatRangeLabel(value);
                return (
                  <button
                    key={p.key}
                    onClick={() => applyPreset(p.key, p.label)}
                    className={`flex w-full cursor-pointer items-center justify-between rounded-lg px-3 py-2 text-sm transition-colors ${
                      active
                        ? "bg-zinc-950 text-zinc-50 dark:bg-zinc-100 dark:text-zinc-950"
                        : "text-zinc-700 hover:bg-zinc-100 dark:hover:bg-zinc-800/70 dark:text-zinc-300"
                    }`}
                  >
                    {p.label}
                    <span className={`text-xs ${active ? "text-zinc-400" : "text-zinc-400"}`}>
                      {formatRangeLabel(presetRange(p.key))}
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="mt-1.5 border-t border-zinc-100 px-1 pb-1 pt-2.5 dark:border-zinc-800">
              <p className="mb-1.5 px-2 text-[11px] font-medium uppercase tracking-wider text-zinc-400">Custom range</p>
              <div className="flex items-center gap-1.5 px-1">
                <input
                  type="date"
                  value={customFrom}
                  max={customTo}
                  onChange={(e) => setCustomFrom(e.target.value)}
                  className="min-w-0 flex-1 rounded-md border border-zinc-200 bg-transparent px-1.5 py-1.5 text-xs outline-none focus:border-zinc-400 dark:border-zinc-700 dark:[color-scheme:dark]"
                />
                <span className="shrink-0 text-xs text-zinc-400">–</span>
                <input
                  type="date"
                  value={customTo}
                  min={customFrom}
                  max={new Date().toISOString().slice(0, 10)}
                  onChange={(e) => setCustomTo(e.target.value)}
                  className="min-w-0 flex-1 rounded-md border border-zinc-200 bg-transparent px-1.5 py-1.5 text-xs outline-none focus:border-zinc-400 dark:border-zinc-700 dark:[color-scheme:dark]"
                />
              </div>
              {customTooLong && (
                <p className="mt-1.5 px-1 text-[11px] text-amber-600 dark:text-amber-400">
                  Ranges are limited to 366 days.
                </p>
              )}
              <div className="mt-2 px-1 pb-1">
                <Button size="sm" className="w-full cursor-pointer" disabled={customTooLong} onClick={applyCustom}>
                  Apply range
                </Button>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
