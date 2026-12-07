"use client";

import {
  Activity,
  BarChart3,
  Bot,
  Coins,
  Gauge,
  Loader2,
  MessageSquare,
  MessagesSquare,
  ShieldAlert,
  Timer,
  TrendingUp,
  Wrench,
} from "lucide-react";
import type { Consumption, OrgConsumption, WorkspaceUsage } from "@/lib/consumption";
import { formatLatency, formatTokens } from "@/lib/consumption";

function StatCard({
  icon,
  label,
  value,
  sub,
  highlight = false,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  sub?: React.ReactNode;
  highlight?: boolean;
}) {
  return (
    <div
      className={`group rounded-xl border p-3.5 transition-all duration-200 hover:-translate-y-0.5 hover:shadow-sm ${
        highlight
          ? "border-zinc-800 bg-zinc-950 text-zinc-50 dark:border-zinc-100 dark:bg-zinc-100 dark:text-zinc-950"
          : "border-zinc-200/70 bg-white text-zinc-950 hover:border-zinc-300 dark:border-zinc-800 dark:bg-zinc-800/50 dark:text-zinc-50 dark:hover:border-zinc-700"
      }`}
    >
      <div className={`flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider ${highlight ? "text-zinc-400" : "text-zinc-400 dark:text-zinc-500"}`}>
        {icon}
        {label}
      </div>
      <p className="mt-2 text-2xl font-semibold tabular-nums tracking-tight">{value}</p>
      {sub && (
        <div className={`mt-1 text-xs ${highlight ? "text-zinc-400" : "text-zinc-500 dark:text-zinc-400"}`}>
          {sub}
        </div>
      )}
    </div>
  );
}

function DailyChart({ perDay }: { perDay: Consumption["per_day"] }) {
  if (perDay.length === 0) {
    return (
      <div className="flex h-36 items-center justify-center rounded-xl border border-dashed border-zinc-200 text-sm text-zinc-400 dark:border-zinc-800">
        No activity in this range
      </div>
    );
  }
  const max = Math.max(...perDay.map((d) => d.total_tokens), 1);
  const W = 100; // viewBox units; bars scale with count
  const step = W / perDay.length;
  return (
    <div>
      <div className="flex h-36 items-end gap-0">
        <svg viewBox={`0 0 ${W} 40`} preserveAspectRatio="none" className="h-full w-full" aria-hidden>
          {perDay.map((d, i) => {
            const h = Math.max((d.total_tokens / max) * 38, d.total_tokens > 0 ? 1.2 : 0);
            return (
              <g key={d.day}>
                <rect
                  x={i * step + step * 0.15}
                  y={40 - h}
                  width={Math.max(step * 0.7, 0.4)}
                  height={h}
                  rx={0.6}
                  className="fill-zinc-300 transition-all duration-300 hover:fill-zinc-500 dark:fill-zinc-700 dark:hover:fill-zinc-400"
                >
                  <title>{`${d.day}: ${formatTokens(d.total_tokens)} tokens · ${d.queries} queries · ${d.answers} answers`}</title>
                </rect>
              </g>
            );
          })}
        </svg>
      </div>
      <div className="mt-2 flex justify-between text-[11px] text-zinc-400 dark:text-zinc-500">
        <span>{perDay[0].day}</span>
        <span>
          {perDay.length} day{perDay.length === 1 ? "" : "s"} · peak {formatTokens(max)}
        </span>
        <span>{perDay[perDay.length - 1].day}</span>
      </div>
    </div>
  );
}

function BreakdownRow({
  label,
  sub,
  count,
  max,
  valueLabel,
}: {
  label: string;
  sub?: string;
  count: number;
  max: number;
  valueLabel: string;
}) {
  const pct = max > 0 ? Math.max((count / max) * 100, 2) : 0;
  return (
    <div className="group flex items-center gap-3">
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-2">
          <span className="min-w-0 truncate text-sm font-medium" title={label}>{label}</span>
          <span className="shrink-0 text-xs tabular-nums text-zinc-400 dark:text-zinc-500">{valueLabel}</span>
        </div>
        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
          <div
            className="h-full rounded-full bg-zinc-400 transition-all duration-500 ease-out-soft group-hover:bg-zinc-500 dark:bg-zinc-600 dark:group-hover:bg-zinc-400"
            style={{ width: `${pct}%` }}
          />
        </div>
        {sub && <p className="mt-0.5 text-[11px] text-zinc-400 dark:text-zinc-500">{sub}</p>}
      </div>
    </div>
  );
}

function WorkspaceSplit({ rows }: { rows: WorkspaceUsage[] }) {
  if (rows.length === 0) return null;
  const max = Math.max(...rows.map((r) => r.total_tokens), 1);
  return (
    <div className="rounded-xl border border-zinc-200/70 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-800/50">
      <div className="mb-3 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
        <BarChart3 className="size-3.5" />
        By workspace
      </div>
      <div className="space-y-3">
        {rows.map((r) => (
          <BreakdownRow
            key={r.workspace_id ?? "global"}
            label={r.workspace_name ?? "Global documents"}
            sub={`${r.queries} queries · ${r.answers} answers`}
            count={r.total_tokens}
            max={max}
            valueLabel={formatTokens(r.total_tokens)}
          />
        ))}
      </div>
    </div>
  );
}

export function ConsumptionPanel({
  data,
  loading,
  error,
  showWorkspaceSplit = false,
  compact = false,
}: {
  data: Consumption | OrgConsumption | null;
  loading?: boolean;
  error?: string | null;
  showWorkspaceSplit?: boolean;
  compact?: boolean;
}) {
  if (loading) {
    return (
      <div className="flex items-center justify-center py-12">
        <Loader2 className="size-5 animate-spin text-zinc-400" />
      </div>
    );
  }
  if (error) {
    return (
      <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">
        {error}
      </p>
    );
  }
  if (!data) return null;

  const t = data.totals;
  const orgData = "per_workspace" in data ? data : null;

  if (t.queries === 0 && t.answers === 0) {
    return (
      <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-zinc-200/80 bg-white/50 py-10 text-center dark:border-zinc-800 dark:bg-zinc-800/40">
        <BarChart3 className="size-6 text-zinc-300 dark:text-zinc-600" />
        <p className="text-sm font-medium">No AI consumption in this range</p>
        <p className="text-xs text-zinc-500 dark:text-zinc-400">
          Stats appear here once chats are started within the selected period.
        </p>
      </div>
    );
  }
  const maxModelTokens = Math.max(...data.models.map((m) => m.prompt_tokens + m.completion_tokens), 1);
  const maxIntent = Math.max(...data.intents.map((i) => i.answers), 1);

  return (
    <div className="space-y-4">
      <div className={`grid grid-cols-2 gap-3 sm:grid-cols-3 ${compact ? "" : "lg:grid-cols-5"}`}>
        <StatCard
          icon={<Coins className="size-3.5" />}
          label="Total tokens"
          value={formatTokens(t.total_tokens)}
          sub={`${formatTokens(t.prompt_tokens)} in · ${formatTokens(t.completion_tokens)} out`}
          highlight={!compact}
        />
        <StatCard icon={<MessageSquare className="size-3.5" />} label="Queries" value={String(t.queries)} />
        <StatCard icon={<Bot className="size-3.5" />} label="Answers" value={String(t.answers)} />
        <StatCard
          icon={<Gauge className="size-3.5" />}
          label="Avg latency"
          value={formatLatency(t.avg_latency_ms)}
        />
        <StatCard
          icon={<MessagesSquare className="size-3.5" />}
          label="Conversations"
          value={String(t.conversations)}
        />
        {!compact && (
          <StatCard icon={<Wrench className="size-3.5" />} label="Tool calls" value={String(t.tool_calls)} />
        )}
        <StatCard
          icon={<ShieldAlert className="size-3.5" />}
          label="Issues"
          value={String(t.failed + t.degraded)}
          sub={t.failed + t.degraded > 0 ? `${t.failed} failed · ${t.degraded} degraded` : "All clean"}
        />
      </div>

      <div className={`grid gap-4 ${showWorkspaceSplit ? "lg:grid-cols-2" : ""}`}>
        <div className="rounded-xl border border-zinc-200/70 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-800/50">
          <div className="mb-3 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
            <TrendingUp className="size-3.5" />
            Tokens per day
          </div>
          <DailyChart perDay={data.per_day} />
        </div>
        {showWorkspaceSplit && <WorkspaceSplit rows={orgData?.per_workspace ?? []} />}
      </div>

      {(data.models.length > 0 || data.intents.length > 0) && (
        <div className="grid gap-4 lg:grid-cols-2">
          {data.models.length > 0 && (
            <div className="rounded-xl border border-zinc-200/70 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-800/50">
              <div className="mb-3 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
                <Activity className="size-3.5" />
                By model
              </div>
              <div className="space-y-3">
                {data.models.map((m) => (
                  <BreakdownRow
                    key={`${m.model}-${m.provider ?? ""}`}
                    label={m.model}
                    sub={m.provider ? `${m.provider} · ${m.answers} answers` : `${m.answers} answers`}
                    count={m.prompt_tokens + m.completion_tokens}
                    max={maxModelTokens}
                    valueLabel={formatTokens(m.prompt_tokens + m.completion_tokens)}
                  />
                ))}
              </div>
            </div>
          )}
          {data.intents.length > 0 && (
            <div className="rounded-xl border border-zinc-200/70 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-800/50">
              <div className="mb-3 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
                <Timer className="size-3.5" />
                By intent
              </div>
              <div className="space-y-3">
                {data.intents.map((i) => (
                  <BreakdownRow
                    key={i.intent}
                    label={i.intent.replace(/_/g, " ")}
                    count={i.answers}
                    max={maxIntent}
                    valueLabel={`${i.answers} answer${i.answers === 1 ? "" : "s"}`}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
