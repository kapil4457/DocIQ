import { apiFetch } from "./api";

export interface ConsumptionTotals {
  conversations: number;
  queries: number;
  answers: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  avg_latency_ms: number | null;
  failed: number;
  degraded: number;
  tool_calls: number;
}

export interface ModelUsage {
  model: string;
  provider: string | null;
  answers: number;
  prompt_tokens: number;
  completion_tokens: number;
}

export interface IntentUsage {
  intent: string;
  answers: number;
}

export interface DailyUsage {
  day: string; // YYYY-MM-DD (UTC)
  queries: number;
  answers: number;
  total_tokens: number;
}

export interface WorkspaceUsage {
  workspace_id: string | null;
  workspace_name: string | null;
  queries: number;
  answers: number;
  total_tokens: number;
}

export interface UserUsage {
  user_id: string;
  name: string;
  email: string;
  role: string;
  queries: number;
  answers: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  conversations: number;
  avg_latency_ms: number | null;
}

export interface ConsumptionRange {
  from: string; // ISO
  to: string; // ISO
}

export interface Consumption extends ConsumptionRange {
  totals: ConsumptionTotals;
  models: ModelUsage[];
  intents: IntentUsage[];
  per_day: DailyUsage[];
}

export interface OrgConsumption extends Consumption {
  per_workspace: WorkspaceUsage[];
  users: UserUsage[];
}

/** ISO date of the first day of the current UTC month. */
export function startOfCurrentMonth(): string {
  const now = new Date();
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1)).toISOString();
}

export function nowIso(): string {
  return new Date().toISOString();
}

export async function fetchMyConsumption(range: ConsumptionRange): Promise<Consumption> {
  const qs = `from=${encodeURIComponent(range.from)}&to=${encodeURIComponent(range.to)}`;
  return apiFetch<Consumption>(`/consumption/me?${qs}`);
}

export async function fetchOrgConsumption(
  organizationId: string,
  range: ConsumptionRange,
  userId?: string,
): Promise<Consumption | OrgConsumption> {
  const qs = new URLSearchParams({ from: range.from, to: range.to });
  if (userId) qs.set("user_id", userId);
  return apiFetch(`/consumption/organization/${organizationId}?${qs.toString()}`);
}

export function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n % 1_000_000 === 0 ? 0 : 1)}M`;
  if (n >= 10_000) return `${Math.round(n / 1000)}K`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(n % 1000 === 0 ? 0 : 1)}K`;
  return String(n);
}

export function formatLatency(ms: number | null): string {
  if (ms === null) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}
