/** AI credits client: self-service balance, org admin allocations, spend graphs.
 * All money is US dollars (2-decimal); the server stores integer cents. */

import { apiFetch } from "./api";

export type SpendCategory = "ingestion" | "response";

export interface AiCreditBalance {
  monthlyCredits: number | null; // dollars/month; null = unlimited (no allocation)
  usedCredits: number;           // dollars spent this period (both categories)
  remainingCredits: number | null; // may be negative = over budget
  ingestionUsd: number;          // document-embedding spend
  responseUsd: number;           // chat/answer-generation spend
  period: string;
}

export interface AiCreditUsageEntry {
  userId: string;
  userName: string;
  userEmail: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  costMicros: number;
  costUsd: number;
  ingestionMicros: number;
  responseMicros: number;
  ingestionUsd: number;
  responseUsd: number;
  calls: number;
}

export interface AiCreditOrgSummary {
  period: string;
  activeUsers: number;
  seats: number;
  totalCostMicros: number;
  totalCostUsd: number;
  ingestionCostMicros: number;
  ingestionCostUsd: number;
  responseCostMicros: number;
  responseCostUsd: number;
  /** Every member's persisted monthly budget (cents) — the display source of truth. */
  allocations: { userId: string; monthlyCents: number }[];
  usage: AiCreditUsageEntry[];
}

export interface AiCreditHistoryEntry {
  task: string;
  provider: string;
  model: string;
  promptTokens: number;
  completionTokens: number;
  costMicros: number;
  costUsd: number;
  category: SpendCategory;
  failed: boolean;
  at: string;
}

export interface AiCreditMe {
  balance: AiCreditBalance;
  history: AiCreditHistoryEntry[];
}

export interface MonthlySpendUser {
  userId: string;
  userName: string;
  costMicros: number;
  costUsd?: number;
}

export interface MonthlySpendPoint {
  period: string;              // YYYY-MM
  totalCostMicros: number;
  totalCostUsd: number;
  ingestionMicros: number;
  ingestionUsd: number;
  responseMicros: number;
  responseUsd: number;
  users: MonthlySpendUser[];
}

export interface UserSpendPoint {
  period: string;
  costMicros: number;
  totalCostUsd: number;
  ingestionMicros: number;
  responseMicros: number;
  calls: number;
}

export function fetchMyAiCredits(period?: string): Promise<AiCreditMe> {
  const qs = period ? `?period=${encodeURIComponent(period)}` : "";
  return apiFetch(`/ai-credits/me${qs}`);
}

export function fetchOrgCreditSummary(orgId: string, period?: string): Promise<AiCreditOrgSummary> {
  const qs = period ? `?period=${encodeURIComponent(period)}` : "";
  return apiFetch<AiCreditOrgSummary>(`/organization/${orgId}/ai-credits${qs}`);
}

export function fetchOrgSpendTimeseries(orgId: string, months = 6): Promise<{ months: MonthlySpendPoint[] }> {
  return apiFetch(`/organization/${orgId}/ai-credits/timeseries?months=${months}`);
}

export function fetchMySpendTimeseries(months = 6): Promise<{ months: UserSpendPoint[] }> {
  return apiFetch(`/ai-credits/me/timeseries?months=${months}`);
}

export function setAiCreditAllocation(
  orgId: string,
  userId: string,
  monthlyDollars: number,
  note?: string,
): Promise<{ userId: string; monthlyDollars: number }> {
  return apiFetch(`/organization/${orgId}/ai-credits/${userId}`, {
    method: "PUT",
    body: JSON.stringify({ monthlyDollars, note }),
  });
}

export function currentPeriod(): string {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}`;
}

export interface AllocationHistoryEntry {
  monthlyCents: number;
  previousCents: number | null;
  note: string | null;
  at: string;
  changedByName: string;
}

export function fetchAllocationHistory(orgId: string, userId: string): Promise<{ userId: string; entries: AllocationHistoryEntry[] }> {
  return apiFetch(`/organization/${orgId}/ai-credits/${userId}/history`);
}
