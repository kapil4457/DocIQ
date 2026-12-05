"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Loader2, UserRound } from "lucide-react";
import { useAuthState } from "@/lib/auth";
import {
  Consumption,
  ConsumptionRange,
  fetchMyConsumption,
  nowIso,
  startOfCurrentMonth,
} from "@/lib/consumption";
import { ConsumptionPanel } from "@/components/stats/consumption-panel";
import { AiCreditsCard } from "@/components/stats/ai-credits-card";
import { RangeFilter } from "@/components/stats/range-filter";

export default function ProfilePage() {
  const { user, ready } = useAuthState();
  const router = useRouter();

  // Range starts null: Date.now() during SSR prerender is forbidden by
  // Cache Components, so the preset is resolved on first client render.
  const [range, setRange] = useState<ConsumptionRange | null>(null);
  const [presetLabel, setPresetLabel] = useState("This month");
  const [data, setData] = useState<Consumption | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (ready && !user) router.replace("/login");
  }, [ready, user, router]);

  useEffect(() => {
    if (range === null) setRange({ from: startOfCurrentMonth(), to: nowIso() });
  }, [range]);

  const load = useCallback(async () => {
    if (!user || !range) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchMyConsumption(range);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load your stats");
    } finally {
      setLoading(false);
    }
  }, [user, range]);

  useEffect(() => {
    load();
  }, [load]);

  if (!ready || !user) {
    return (
      <main className="flex flex-1 items-center justify-center">
        <Loader2 className="size-6 animate-spin text-zinc-400" />
      </main>
    );
  }

  const initials = user.name
    .split(" ")
    .map((p) => p[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  return (
    <main className="mx-auto w-full max-w-4xl flex-1 animate-in fade-in duration-300 px-4 py-10">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-4">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-full bg-zinc-950 text-sm font-semibold text-zinc-50 dark:bg-zinc-100 dark:text-zinc-950">
            {initials}
          </span>
          <div>
            <h1 className="flex items-center gap-2.5 text-2xl font-semibold tracking-tight">
              <UserRound className="size-6 text-zinc-400" />
              Profile
            </h1>
            <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
              {user.name} · {user.email}
              <span className="mx-1.5 text-zinc-300 dark:text-zinc-600">·</span>
              <span className="capitalize">{user.role.replace(/_/g, " ")}</span>
            </p>
          </div>
        </div>
        {range && (
          <RangeFilter
            value={range}
            align="right"
            onChange={(r, label) => {
              setRange(r);
              setPresetLabel(label);
            }}
          />
        )}
      </div>

      <p className="mt-8 mb-4 text-sm font-medium text-zinc-700 dark:text-zinc-300">
        Your AI consumption · <span className="text-zinc-500 dark:text-zinc-400">{presetLabel}</span>
      </p>
      <ConsumptionPanel data={data} loading={loading} error={error} />

      <AiCreditsCard />
    </main>
  );
}
