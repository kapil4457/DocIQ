"use client";

import { useMemo, useState } from "react";
import type { MonthlySpendPoint, UserSpendPoint } from "@/lib/ai-credits";

/**
 * Monthly-spend charts (plain SVG, no chart dependency).
 *
 * Org chart: stacked bars by member (identity = color, fixed slot order;
 * >5 members fold into "Other"), thin marks with 4px rounded data-ends,
 * 2px surface gaps between segments, legend + direct labels (light-mode
 * contrast WARN obligates visible labels), per-bar hover tooltip, and a
 * table fallback below (also the accessibility answer).
 *
 * User chart: single-series line with area fill, crosshair + tooltip;
 * one series → no legend (the title names it).
 *
 * Palette: validated with the dataviz six-checks script for both modes.
 * Light slots (#257de0 #f47230 #00b894 #f2a600 #ee7fac) — contrast WARN
 * accepted with direct labels + table; dark slots pass fully.
 */

const LIGHT_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"];
const DARK_SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"];

const fmtUsd = (micros: number) =>
  `$${(micros / 1_000_000).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const fmtPeriod = (p: string) => {
  const [y, m] = p.split("-");
  const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${names[Number(m) - 1] ?? p} ${y}`;
};

function useSeriesColors() {
  return useMemo(() => {
    // CSS custom props swap light/dark; JS needs concrete values for SVG fills,
    // so resolve from the document when available.
    if (typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-color-scheme: dark)").matches) {
      return DARK_SERIES;
    }
    return LIGHT_SERIES;
  }, []);
}

// ---------------------------------------------------------------- org chart

export function OrgSpendChart({ months }: { months: MonthlySpendPoint[] }) {
  const palette = useSeriesColors();
  const [hover, setHover] = useState<{ period: string; x: number; y: number } | null>(null);

  const data = useMemo(() => {
    const perUser = new Map<string, string>();
    for (const m of months) {
      for (const u of m.users) perUser.set(u.userId, u.userName);
    }
    // stable identity order: by total spend desc, capped at 5, rest → Other
    const totals = new Map<string, number>();
    for (const m of months) {
      for (const u of m.users) totals.set(u.userId, (totals.get(u.userId) ?? 0) + u.costMicros);
    }
    const ordered = [...totals.entries()].sort((a, b) => b[1] - a[1]);
    const top = ordered.slice(0, 5).map(([id]) => id);
    const other = ordered.slice(5).map(([id]) => id);
    return { perUser, top, other, totals: ordered };
  }, [months]);

  const maxCents = Math.max(1, ...months.map((m) => m.totalCostMicros || 0));
  const W = 560, H = 200, PAD_L = 8, PAD_B = 22, PAD_T = 10;
  const barW = Math.min(56, (W - PAD_L) / Math.max(months.length, 1) - 10);
  const scale = (cents: number) => Math.min(H - PAD_B - PAD_T, Math.max(0, (cents || 0) / maxCents) * (H - PAD_B - PAD_T));

  if (!months.length) return null;

  const legendUsers = data.top
    .map((id) => ({ id, name: data.perUser.get(id) ?? id }))
    .concat(data.other.length ? [{ id: "__other__", name: `Other (${data.other.length})` }] : []);

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pb-2">
        {legendUsers.map((u, i) => (
          <span key={u.id} className="inline-flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400">
            <span
              aria-hidden
              className="inline-block size-2.5 rounded-sm"
              style={{ backgroundColor: u.id === "__other__" ? "#a1a1aa" : palette[i % palette.length] }}
            />
            {u.name}
          </span>
        ))}
      </div>
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Monthly AI spend by member">
          {/* recessive grid: 3 horizontal guides */}
          {[0.25, 0.5, 0.75].map((f) => (
            <line key={f} x1={PAD_L} x2={W - 4}
                  y1={H - PAD_B - scale(maxCents * f)} y2={H - PAD_B - scale(maxCents * f)}
                  className="stroke-zinc-200/70 dark:stroke-zinc-800" strokeWidth={1} />
          ))}
          {months.map((m, mi) => {
            const x = PAD_L + mi * ((W - PAD_L) / months.length) + 5;
            let yCursor = H - PAD_B;
            const segs: { id: string; micros: number; y: number; h: number }[] = [];
            for (const id of data.top) {
              const u = m.users.find((s) => s.userId === id);
              if (!u?.costMicros) continue;
              const h = scale(u.costMicros);
              segs.push({ id, micros: u.costMicros, y: yCursor - h, h });
              yCursor -= h;
            }
            const otherMicros = m.users
              .filter((u) => data.other.includes(u.userId))
              .reduce((acc, u) => acc + u.costMicros, 0);
            if (otherMicros > 0) {
              const h = scale(otherMicros);
              segs.push({ id: "__other__", micros: otherMicros, y: yCursor - h, h });
              yCursor -= h;
            }
            return (
              <g key={m.period}
                 onMouseEnter={(e) => {
                    const rect = (e.currentTarget as SVGElement).ownerSVGElement!.getBoundingClientRect();
                    setHover({ period: m.period, x: e.clientX - rect.left, y: e.clientY - rect.top });
                  }}
                 onMouseLeave={() => setHover(null)}>
                {/* hit target bigger than the mark */}
                <rect x={x - 6} y={PAD_T} width={barW + 12} height={H - PAD_B - PAD_T} fill="transparent" />
                {segs.map((s, si) => (
                  <rect key={s.id} x={x} y={s.y} width={barW} height={Math.max(s.h - 2, 1)}
                        rx={si === segs.length - 1 ? 4 : 0}
                        fill={s.id === "__other__" ? "#a1a1aa" : palette[data.top.indexOf(s.id) % palette.length]} />
                ))}
                {/* direct label: only the month total, never per-segment numbers */}
                <text x={x + barW / 2} y={H - 8} textAnchor="middle"
                      className="fill-zinc-500 dark:fill-zinc-400" fontSize={10}>
                  {fmtPeriod(m.period)}
                </text>
                {m.totalCostMicros > 0 && (
                  <text x={x + barW / 2} y={PAD_T - 1} textAnchor="middle"
                        className="fill-zinc-700 dark:fill-zinc-300" fontSize={10} fontWeight={600}>
                    {fmtUsd(m.totalCostMicros)}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
        {hover && (() => {
          const m = months.find((p) => p.period === hover.period);
          if (!m) return null;
          return (
            <div className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-full rounded-md border border-zinc-200 bg-white px-3 py-2 text-xs shadow-md dark:border-zinc-700 dark:bg-zinc-900"
                 style={{ left: hover.x, top: hover.y - 8 }}>
              <div className="font-semibold mb-1">{fmtPeriod(m.period)} — {fmtUsd(m.totalCostMicros)}</div>
              {m.users.slice(0, 5).map((u) => (
                <div key={u.userId} className="flex justify-between gap-4 text-zinc-600 dark:text-zinc-400">
                  <span className="truncate">{u.userName}</span>
                  <span className="tabular-nums">{fmtUsd(u.costMicros)}</span>
                </div>
              ))}
              {m.users.length > 5 && (
                <div className="text-zinc-500">+{m.users.length - 5} more</div>
              )}
            </div>
          );
        })()}
      </div>

      {/* table fallback — the accessibility answer + the numbers behind the bars */}
      <details className="mt-3">
        <summary className="cursor-pointer text-xs text-zinc-500 hover:text-zinc-700 dark:text-zinc-400 dark:hover:text-zinc-300">
          View as table
        </summary>
        <table className="mt-2 w-full text-xs">
          <thead className="text-left text-zinc-500">
            <tr><th className="py-1">Month</th><th className="py-1 text-right">Spend</th><th className="py-1 text-right">Members</th></tr>
          </thead>
          <tbody>
            {months.map((m) => (
              <tr key={m.period} className="border-t border-zinc-100 dark:border-zinc-800">
                <td className="py-1">{fmtPeriod(m.period)}</td>
                <td className="py-1 text-right tabular-nums">{fmtUsd(m.totalCostMicros)}</td>
                <td className="py-1 text-right tabular-nums">{m.users.length}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

// --------------------------------------------------------------- user chart

/** Member chart: two spend categories stacked per month (ingestion =
 * document embedding, response = chat generation). Two series → legend
 * required; 2px surface gaps between segments; hover tooltip per month. */
export function UserSpendChart({ months }: { months: UserSpendPoint[] }) {
  const palette = useSeriesColors();
  const [hover, setHover] = useState<{ period: string; x: number; y: number } | null>(null);
  const W = 560, H = 180, PAD_B = 22, PAD_T = 10;
  const maxCents = Math.max(1, ...months.map((m) => m.costMicros || 0));
  const scale = (cents: number) => Math.min(H - PAD_B - PAD_T, Math.max(0, (cents || 0) / maxCents) * (H - PAD_B - PAD_T));
  const barW = Math.min(48, (W - 12) / Math.max(months.length, 1) - 10);
  if (!months.length) return null;

  const CATEGORIES = [
    { key: "response" as const, label: "Response generation", color: palette[0] },
    { key: "ingestion" as const, label: "Ingestion (embedding)", color: palette[1] },
  ];

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pb-2">
        {CATEGORIES.map((c) => (
          <span key={c.key} className="inline-flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400">
            <span aria-hidden className="inline-block size-2.5 rounded-sm" style={{ backgroundColor: c.color }} />
            {c.label}
          </span>
        ))}
      </div>
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Your monthly AI spend by category">
          {[0.25, 0.5, 0.75].map((f) => (
            <line key={f} x1={6} x2={W - 6}
                  y1={H - PAD_B - scale(maxCents * f)} y2={H - PAD_B - scale(maxCents * f)}
                  className="stroke-zinc-200/70 dark:stroke-zinc-800" strokeWidth={1} />
          ))}
          {months.map((m, mi) => {
            const x = 6 + mi * ((W - 12) / months.length) + 4;
            let yCursor = H - PAD_B;
            const segs = CATEGORIES.map((c) => {
              const cents = c.key === "ingestion" ? m.ingestionMicros : m.responseMicros;
              const h = scale(cents);
              const seg = { cents, y: yCursor - h, h, color: c.color, label: c.label };
              yCursor -= h;
              return seg;
            }).filter((seg) => seg.cents > 0);
            return (
              <g key={m.period}
                 onMouseEnter={(e) => {
                    const rect = (e.currentTarget as SVGElement).ownerSVGElement!.getBoundingClientRect();
                    setHover({ period: m.period, x: e.clientX - rect.left, y: e.clientY - rect.top });
                  }}
                 onMouseLeave={() => setHover(null)}>
                <rect x={x - 6} y={PAD_T} width={barW + 12} height={H - PAD_B - PAD_T} fill="transparent" />
                {segs.map((s, si) => (
                  <rect key={s.label} x={x} y={s.y} width={barW} height={Math.max(s.h - 2, 1)}
                        rx={si === segs.length - 1 ? 4 : 0} fill={s.color} />
                ))}
                {m.costMicros > 0 && (
                  <text x={x + barW / 2} y={PAD_T - 1} textAnchor="middle"
                        className="fill-zinc-700 dark:fill-zinc-300" fontSize={10} fontWeight={600}>
                    {fmtUsd(m.costMicros)}
                  </text>
                )}
                <text x={x + barW / 2} y={H - 8} textAnchor="middle"
                      className="fill-zinc-500 dark:fill-zinc-400" fontSize={10}>
                  {fmtPeriod(m.period)}
                </text>
              </g>
            );
          })}
        </svg>
        {hover && (() => {
          const m = months.find((p) => p.period === hover.period);
          if (!m) return null;
          return (
            <div className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-full rounded-md border border-zinc-200 bg-white px-3 py-2 text-xs shadow-md dark:border-zinc-700 dark:bg-zinc-900"
                 style={{ left: hover.x, top: hover.y - 8 }}>
              <div className="font-semibold mb-1">{fmtPeriod(m.period)} — {fmtUsd(m.costMicros)}</div>
              <div className="flex justify-between gap-4 text-zinc-600 dark:text-zinc-400">
                <span>Response generation</span>
                <span className="tabular-nums">{fmtUsd(m.responseMicros)}</span>
              </div>
              <div className="flex justify-between gap-4 text-zinc-600 dark:text-zinc-400">
                <span>Ingestion (embedding)</span>
                <span className="tabular-nums">{fmtUsd(m.ingestionMicros)}</span>
              </div>
              <div className="mt-1 text-zinc-500">{m.calls} model calls</div>
            </div>
          );
        })()}
      </div>
      <details className="mt-3">
        <summary className="cursor-pointer text-xs text-zinc-500 hover:text-zinc-700 dark:text-zinc-400 dark:hover:text-zinc-300">
          View as table
        </summary>
        <table className="mt-2 w-full text-xs">
          <thead className="text-left text-zinc-500">
            <tr><th className="py-1">Month</th><th className="py-1 text-right">Response</th><th className="py-1 text-right">Ingestion</th><th className="py-1 text-right">Total</th></tr>
          </thead>
          <tbody>
            {months.map((m) => (
              <tr key={m.period} className="border-t border-zinc-100 dark:border-zinc-800">
                <td className="py-1">{fmtPeriod(m.period)}</td>
                <td className="py-1 text-right tabular-nums">{fmtUsd(m.responseMicros)}</td>
                <td className="py-1 text-right tabular-nums">{fmtUsd(m.ingestionMicros)}</td>
                <td className="py-1 text-right tabular-nums font-medium">{fmtUsd(m.costMicros)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
