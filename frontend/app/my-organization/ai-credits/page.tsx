"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Coins, Loader2, ChevronLeft, Save, Users } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { useAuth } from "@/lib/auth";
import { apiFetch } from "@/lib/api";
import { useToastHelpers } from "@/components/ui/toast";
import { RateLimitError } from "@/lib/rate-limit";
import {
  AiCreditOrgSummary,
  AllocationHistoryEntry,
  currentPeriod,
  fetchAllocationHistory,
  fetchOrgCreditSummary,
  fetchOrgSpendTimeseries,
  setAiCreditAllocation,
  MonthlySpendPoint,
} from "@/lib/ai-credits";
import { OrgSpendChart } from "@/components/stats/spend-charts";

interface MemberRow {
  id: string;
  name: string;
  email: string;
  role: string;
}

/** Org super-admin view: grant monthly AI credits per member and see the
 * per-member usage that forms the org's monthly charging basis. */
export default function AiCreditsPage() {
  const user = useAuth();
  const router = useRouter();
  const { success, error: toastError } = useToastHelpers();

  const [summary, setSummary] = useState<AiCreditOrgSummary | null>(null);
  const [members, setMembers] = useState<MemberRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [period, setPeriod] = useState("");
  // pending edits keyed by userId
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [savingId, setSavingId] = useState<string | null>(null);
  // server-driven: persisted allocations by userId (null = unlimited)
  const [allocations, setAllocations] = useState<Record<string, number | null>>({});
  const [timeseries, setTimeseries] = useState<MonthlySpendPoint[]>([]);
  // per-member allocation audit trail: userId → entries (fetched on expand)
  const [historyByUser, setHistoryByUser] = useState<Record<string, AllocationHistoryEntry[]>>({});
  const [historyOpen, setHistoryOpen] = useState<Record<string, boolean>>({});
  const [historyLoading, setHistoryLoading] = useState<string | null>(null);

  const isAdmin = user?.role === "org_super_admin" || user?.role === "super_admin";
  const orgId = user?.organizationId ?? null;

  const load = useCallback(async () => {
    if (!orgId) return;
    try {
      const [data, memberRes, ts] = await Promise.all([
        fetchOrgCreditSummary(orgId, period),
        apiFetch<{ users: MemberRow[] }>(
          `/user/organization/${orgId}/users?page=1&pageSize=100`
        ),
        fetchOrgSpendTimeseries(orgId, 6),
      ]);
      setSummary(data);
      setMembers(memberRes.users ?? []);
      setTimeseries(ts.months ?? []);
      setPeriod(data.period);
      setAllocations(Object.fromEntries(
        (data.allocations ?? []).map((a) => [a.userId, a.monthlyCents / 100])
      ));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load AI credits");
    } finally {
      setLoading(false);
    }
  }, [orgId, period]);

  const toggleHistory = async (userId: string) => {
    const next = !historyOpen[userId];
    setHistoryOpen((prev) => ({ ...prev, [userId]: next }));
    if (!next || historyByUser[userId]) return;
    setHistoryLoading(userId);
    try {
      const res = await fetchAllocationHistory(orgId!, userId);
      setHistoryByUser((prev) => ({ ...prev, [userId]: res.entries ?? [] }));
    } catch (e) {
      toastError("Failed to load history", e instanceof Error ? e.message : "Unknown error");
    } finally {
      setHistoryLoading(null);
    }
  };

  useEffect(() => {
    if (!isAdmin || !orgId) return;
    let alive = true;
    (async () => {
      try {
        const [data, memberRes, ts] = await Promise.all([
          fetchOrgCreditSummary(orgId, period),
          apiFetch<{ users: MemberRow[] }>(
            `/user/organization/${orgId}/users?page=1&pageSize=100`
          ),
          fetchOrgSpendTimeseries(orgId, 6),
        ]);
        if (!alive) return;
        setSummary(data);
        setMembers(memberRes.users ?? []);
        setTimeseries(ts.months ?? []);
        setPeriod(data.period);
        setAllocations(Object.fromEntries(
          (data.allocations ?? []).map((a) => [a.userId, a.monthlyCents / 100])
        ));
        setError(null);
      } catch (e) {
        if (!alive) return;
        setError(e instanceof Error ? e.message : "Failed to load AI credits");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => { alive = false; };
  }, [isAdmin, orgId, period]);

  const save = async (userId: string) => {
    const raw = drafts[userId];
    if (raw === undefined) return;
    const value = Number(raw);
    if (!Number.isFinite(value) || value < 0) {
      toastError("Invalid allocation", "Budget must be a non-negative dollar amount.");
      return;
    }
    setSavingId(userId);
    try {
      await setAiCreditAllocation(orgId!, userId, value);
      setDrafts((prev) => {
        const next = { ...prev };
        delete next[userId];
        return next;
      });
      success("Allocation saved", `$${value.toFixed(2)}/month granted`);
      load();
    } catch (e) {
      if (e instanceof RateLimitError) {
        toastError("Rate limited", `Try again in ${e.retryAfterSeconds}s`);
      } else {
        toastError("Failed to save", e instanceof Error ? e.message : "Unknown error");
      }
    } finally {
      setSavingId(null);
    }
  };

  if (!user) {
    return (
      <main className="flex flex-1 items-center justify-center px-4">
        <Loader2 className="size-6 animate-spin text-zinc-400" />
      </main>
    );
  }

  if (!isAdmin) {
    return (
      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-10">
        <div className="rounded-lg border border-zinc-200 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
          <h1 className="text-lg font-semibold">AI credits</h1>
          <p className="mt-2 text-sm text-zinc-500">
            Only organization super admins can manage member AI credit
            allocations. Your own balance is on your profile page.
          </p>
          <Button variant="outline" className="mt-4" onClick={() => router.push("/settings")}>
            <ChevronLeft className="size-4" /> Back
          </Button>
        </div>
      </main>
    );
  }

  return (
    <main className="mx-auto w-full max-w-4xl flex-1 animate-in fade-in duration-300 px-4 py-10">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2.5 text-2xl font-semibold tracking-tight">
            <Coins className="size-6 text-zinc-400" />
            AI credits
          </h1>
          <p className="mt-1 text-sm text-zinc-500">
            Set each member&apos;s monthly AI budget in dollars. Usage resets on
            the 1st of every month.
          </p>
        </div>
        <Button variant="outline" onClick={() => router.push("/my-organization")}>
          <ChevronLeft className="size-4" /> Organization
        </Button>
      </div>

      {loading ? (
        <div className="flex justify-center py-24">
          <Loader2 className="size-6 animate-spin text-zinc-400" />
        </div>
      ) : error ? (
        <div className="mt-8 rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-800 dark:bg-rose-950 dark:text-rose-300">
          {error}
        </div>
      ) : (
        <>
          <section className="mt-8">
            <div className="mb-3 grid grid-cols-1 gap-3 text-sm sm:grid-cols-3">
              <div className="rounded-lg border border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
                <div className="text-xs uppercase tracking-wide text-zinc-500">Ingestion (period)</div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  ${(summary?.ingestionCostUsd ?? 0).toFixed(2)}
                </div>
                <div className="text-[11px] text-zinc-500">document embedding</div>
              </div>
              <div className="rounded-lg border border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
                <div className="text-xs uppercase tracking-wide text-zinc-500">Response (period)</div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  ${(summary?.responseCostUsd ?? 0).toFixed(2)}
                </div>
                <div className="text-[11px] text-zinc-500">chat & generation</div>
              </div>
              <div className="rounded-lg border border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
                <div className="text-xs uppercase tracking-wide text-zinc-500">Total (period)</div>
                <div className="mt-1 text-lg font-semibold tabular-nums">
                  ${(summary?.totalCostUsd ?? 0).toFixed(2)}
                </div>
                <div className="text-[11px] text-zinc-500">both categories</div>
              </div>
            </div>
            <h2 className="mb-3 text-lg font-semibold tracking-tight">Monthly spend</h2>
            <OrgSpendChart months={timeseries} />
          </section>

          <section className="mt-8">
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <h2 className="text-lg font-semibold tracking-tight">
                Usage — {summary?.period ?? period}
              </h2>
              <Badge>
                {summary?.activeUsers ?? 0} active of {summary?.seats ?? 0} members
              </Badge>
              <div className="ml-auto flex items-center gap-2">
                <Input
                  value={period}
                  onChange={(e) => setPeriod(e.target.value)}
                  placeholder="YYYY-MM"
                  className="w-28"
                  aria-label="Billing period"
                />
              </div>
            </div>
            {!summary?.usage.length ? (
              <p className="text-sm text-zinc-500">
                No AI usage recorded for this period yet.
              </p>
            ) : (
              <div className="overflow-hidden rounded-lg border border-zinc-200 dark:border-zinc-800 dark:border-zinc-700">
                <div className="overflow-x-auto"><table className="w-full text-sm">
                  <thead className="bg-zinc-50 text-left text-xs uppercase tracking-wide text-zinc-500/50 dark:bg-zinc-800/50">
                    <tr>
                      <th className="px-4 py-2.5">Member</th>
                      <th className="px-4 py-2.5 text-right">Calls</th>
                      <th className="px-4 py-2.5 text-right">Ingestion</th>
                      <th className="px-4 py-2.5 text-right">Response</th>
                      <th className="px-4 py-2.5 text-right">Total</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.usage.map((u) => (
                      <tr key={u.userId} className="border-t border-zinc-100 dark:border-zinc-800">
                        <td className="px-4 py-2.5">
                          <div className="font-medium">{u.userName}</div>
                          <div className="text-xs text-zinc-500">{u.userEmail}</div>
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">{u.calls}</td>
                        <td className="px-4 py-2.5 text-right tabular-nums">{u.ingestionUsd.toFixed(2)}</td>
                        <td className="px-4 py-2.5 text-right tabular-nums">{u.responseUsd.toFixed(2)}</td>
                        <td className="px-4 py-2.5 text-right font-medium tabular-nums">{u.costUsd.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table></div>
              </div>
            )}
          </section>

          <section className="mt-10">
            <div className="mb-4 flex items-center gap-2">
              <Users className="size-4.5 text-zinc-400" />
              <h2 className="text-lg font-semibold tracking-tight">Member allocations</h2>
            </div>
            <p className="mb-4 text-sm text-zinc-500">
              Members without an allocation have unlimited AI usage. Setting a
              value starts enforcing the monthly budget immediately.
            </p>
            <div className="space-y-3">
              {members.map((m) => {
                const allocation = allocations[m.id];
                const draft = drafts[m.id];
                const usage = summary?.usage.find((u) => u.userId === m.id);
                return (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-center gap-3 rounded-lg border border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700"
                  >
                    <div className="min-w-40 flex-1">
                      <div className="text-sm font-medium">{m.name}</div>
                      <div className="text-xs text-zinc-500">{m.email}</div>
                    </div>
                    <span className="text-xs tabular-nums text-zinc-500">
                      {usage
                        ? `${usage.ingestionUsd.toFixed(2)} ing + ${usage.responseUsd.toFixed(2)} resp`
                        : "no usage"}
                    </span>
                    <Badge>
                      {allocation === undefined
                        ? "unlimited"
                        : `$${(allocation ?? 0).toFixed(2)}/month`}
                    </Badge>
                    <Input
                      value={draft ?? ""}
                      onChange={(e) =>
                        setDrafts((prev) => ({ ...prev, [m.id]: e.target.value }))
                      }
                      placeholder="dollars/month"
                      inputMode="decimal"
                      className="w-36"
                      aria-label={`Monthly dollars for ${m.name}`}
                    />
                    <Button
                      size="sm"
                      disabled={draft === undefined || savingId === m.id}
                      onClick={() => save(m.id)}
                    >
                      {savingId === m.id ? (
                        <Loader2 className="size-4 animate-spin" />
                      ) : (
                        <Save className="size-4" />
                      )}
                      Save
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      aria-expanded={!!historyOpen[m.id]}
                      onClick={() => toggleHistory(m.id)}
                    >
                      History
                    </Button>
                  </div>
                );
              })}
              {members.filter((m) => historyOpen[m.id]).map((m) => (
                <div key={`hist-${m.id}`} className="rounded-lg border border-zinc-200 bg-zinc-50 px-4 py-3 dark:border-zinc-800/60 dark:bg-zinc-800/50 dark:border-zinc-700">
                  <div className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">
                    Allocation history — {m.name}
                  </div>
                  {historyLoading === m.id ? (
                    <Loader2 className="size-4 animate-spin text-zinc-400" />
                  ) : (historyByUser[m.id] ?? []).length === 0 ? (
                    <p className="text-xs text-zinc-500">
                      No allocation changes recorded yet.
                    </p>
                  ) : (
                    <ul className="space-y-1 text-xs text-zinc-600 dark:text-zinc-400">
                      {(historyByUser[m.id] ?? []).map((h, i) => (
                        <li key={i} className="flex flex-wrap justify-between gap-2">
                          <span>
                            <span className="font-medium tabular-nums">
                              ${(h.monthlyCents / 100).toFixed(2)}/month
                            </span>
                            {h.previousCents !== null && (
                              <span className="text-zinc-500">
                                {" "}(was ${(h.previousCents / 100).toFixed(2)})
                              </span>
                            )}
                            {h.note ? <span className="text-zinc-500"> · {h.note}</span> : null}
                          </span>
                          <span className="text-zinc-500">
                            by {h.changedByName} · {new Date(h.at).toLocaleString()}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </main>
  );
}
