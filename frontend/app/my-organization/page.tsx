"use client";

import { useState, useEffect, useCallback } from "react";
import { useRouter } from "next/navigation";
import {
  Users, UserPlus, Coins, Trash2, Loader2, ShieldCheck, KeyRound, ChevronLeft, ChevronRight, Check,
  ChevronDown, Search, BarChart3,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { Dialog, DialogHeader, DialogTitle, DialogDescription, DialogClose } from "@/components/ui/dialog";
import { useAuth } from "@/lib/auth";
import { apiFetch } from "@/lib/api";
import {
  Consumption,
  ConsumptionRange,
  OrgConsumption,
  fetchOrgConsumption,
  nowIso,
  startOfCurrentMonth,
} from "@/lib/consumption";
import { ConsumptionPanel } from "@/components/stats/consumption-panel";
import { RangeFilter } from "@/components/stats/range-filter";

interface OrgUserRow {
  id: string;
  name: string;
  email: string;
  role: "participant" | "org_admin" | "org_super_admin";
}

interface PagedUsers {
  users: OrgUserRow[];
  total: number;
  page: number;
  pageSize: number;
}

const PAGE_SIZE = 8;

export default function MyOrganizationPage() {
  const user = useAuth();
  const router = useRouter();
  const [data, setData] = useState<PagedUsers | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [addOpen, setAddOpen] = useState(false);
  const [resetUser, setResetUser] = useState<OrgUserRow | null>(null);
  const [creds, setCreds] = useState<{ email: string; temporaryPassword: string } | null>(null);

  // Range starts null: Date.now() during SSR prerender is forbidden by
  // Cache Components, so the preset is resolved on first client render.
  const [range, setRange] = useState<ConsumptionRange | null>(null);
  const [presetLabel, setPresetLabel] = useState("This month");
  const [orgStats, setOrgStats] = useState<OrgConsumption | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [statsError, setStatsError] = useState<string | null>(null);

  const [expanded, setExpanded] = useState<string | null>(null);
  const [userDetail, setUserDetail] = useState<Record<string, Consumption | null>>({});
  const [detailLoading, setDetailLoading] = useState<string | null>(null);

  const orgId = user?.organizationId;
  const isOrgSuperAdmin = user?.role === "org_super_admin";

  useEffect(() => {
    if (user === null) return;
    if (!isOrgSuperAdmin || !orgId) router.replace("/");
  }, [user, isOrgSuperAdmin, orgId, router]);

  const load = useCallback(
    async (p: number, q: string) => {
      if (!orgId) return;
      setLoading(true);
      setError(null);
      try {
        const qs = new URLSearchParams({ page: String(p), pageSize: String(PAGE_SIZE) });
        if (q.trim()) qs.set("search", q.trim());
        const res = await apiFetch<PagedUsers>(`/user/organization/${orgId}/users?${qs.toString()}`);
        setData(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load users");
        setData(null);
      } finally {
        setLoading(false);
      }
    },
    [orgId]
  );

  useEffect(() => {
    if (isOrgSuperAdmin && orgId) {
      const t = setTimeout(() => load(page, search), search ? 300 : 0);
      return () => clearTimeout(t);
    }
  }, [isOrgSuperAdmin, orgId, page, search, load]);

  useEffect(() => {
    if (range === null) setRange({ from: startOfCurrentMonth(), to: nowIso() });
  }, [range]);

  const loadOrgStats = useCallback(async () => {
    if (!orgId || !range) return;
    setStatsLoading(true);
    setStatsError(null);
    try {
      const res = (await fetchOrgConsumption(orgId, range)) as OrgConsumption;
      setOrgStats(res);
    } catch (err) {
      setStatsError(err instanceof Error ? err.message : "Failed to load consumption");
    } finally {
      setStatsLoading(false);
    }
  }, [orgId, range]);

  useEffect(() => {
    loadOrgStats();
  }, [loadOrgStats]);

  const toggleUser = async (u: OrgUserRow) => {
    if (!orgId || !range) return;
    if (expanded === u.id) {
      setExpanded(null);
      return;
    }
    setExpanded(u.id);
    if (userDetail[u.id] === undefined) {
      setDetailLoading(u.id);
      try {
        const res = (await fetchOrgConsumption(orgId, range, u.id)) as Consumption;
        setUserDetail((prev) => ({ ...prev, [u.id]: res }));
      } catch {
        setUserDetail((prev) => ({ ...prev, [u.id]: null }));
      } finally {
        setDetailLoading(null);
      }
    }
  };

  // Range changes invalidate cached per-user detail panels.
  useEffect(() => {
    setUserDetail({});
  }, [range]);

  const toggleRole = async (u: OrgUserRow) => {
    if (!orgId) return;
    const nextRole = u.role === "org_admin" ? "participant" : "org_admin";
    await apiFetch(`/user/organization/${orgId}/users/${u.id}/role`, {
      method: "PATCH",
      body: JSON.stringify({ role: nextRole }),
    });
    load(page, search);
  };

  const removeUser = async (u: OrgUserRow) => {
    if (!orgId) return;
    await apiFetch(`/user/organization/${orgId}/users/${u.id}`, { method: "DELETE" });
    load(page, search);
  };

  if (!user || !isOrgSuperAdmin || !orgId) {
    return (
      <main className="flex flex-1 items-center justify-center px-4">
        <Loader2 className="size-6 animate-spin text-zinc-400" />
      </main>
    );
  }

  const totalPages = data ? Math.max(1, Math.ceil(data.total / PAGE_SIZE)) : 1;

  return (
    <main className="mx-auto w-full max-w-4xl flex-1 animate-in fade-in duration-300 px-4 py-10">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2.5 text-2xl font-semibold tracking-tight">
            <Users className="size-6 text-zinc-400" />
            My Organization
          </h1>
          <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
            Add members, promote admins, and manage access for your organization.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" onClick={() => router.push("/my-organization/ai-credits")} className="cursor-pointer">
            <Coins className="size-4" />
            AI credits
          </Button>
          <Button onClick={() => setAddOpen(true)} className="cursor-pointer">
            <UserPlus className="size-4" />
            Add user
          </Button>
        </div>
      </div>

      {/* ---- Organization consumption ---- */}
      <section className="mt-8">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-lg font-semibold tracking-tight">
              <BarChart3 className="size-4.5 text-zinc-400" />
              AI consumption
            </h2>
            <p className="mt-0.5 text-sm text-zinc-500 dark:text-zinc-400">
              Aggregated across every member conversation · {presetLabel.toLowerCase()}
            </p>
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
        <ConsumptionPanel data={orgStats} loading={statsLoading} error={statsError} showWorkspaceSplit />
      </section>

      {/* ---- Members ---- */}
      <section className="mt-10">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-semibold tracking-tight">Members</h2>
          <div className="relative w-full sm:w-72">
            <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-zinc-400" />
            <Input
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Search by name or email…"
              className="pl-9"
              aria-label="Search members"
            />
          </div>
        </div>

        <div className="overflow-hidden rounded-2xl border border-zinc-200/70 bg-white shadow-sm dark:border-zinc-800/70 dark:bg-zinc-800/50">
          {loading && !data ? (
            <div className="flex items-center justify-center py-24">
              <Loader2 className="size-6 animate-spin text-zinc-400" />
            </div>
          ) : error ? (
            <div className="flex flex-col items-center gap-3 py-16 text-center">
              <p className="text-sm text-zinc-500 dark:text-zinc-400">{error}</p>
              <Button variant="outline" size="sm" onClick={() => load(page, search)} className="cursor-pointer">Try again</Button>
            </div>
          ) : !data || data.users.length === 0 ? (
            <div className="flex flex-col items-center gap-2 py-16 text-center">
              <Users className="size-8 text-zinc-300 dark:text-zinc-600" />
              <p className="text-sm font-medium">
                {search ? "No members match your search" : "No members yet"}
              </p>
              <p className="text-sm text-zinc-500 dark:text-zinc-400">
                {search ? "Try a different name or email." : "Add your first teammate to get started."}
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-zinc-100 dark:divide-zinc-800/50">
              {data.users.map((u) => {
                const isSelf = u.id === user.userId;
                const isOrgSuperAdminRow = u.role === "org_super_admin";
                const isOpen = expanded === u.id;
                return (
                  <li key={u.id} className="transition-colors">
                    <div
                      className={`flex flex-wrap items-center gap-3 px-4 py-3 transition-colors ${
                        isOpen
                          ? "bg-zinc-50/80 dark:bg-zinc-800/40"
                          : "hover:bg-zinc-50/70 dark:hover:bg-zinc-800/30"
                      }`}
                    >
                      <button
                        onClick={() => toggleUser(u)}
                        aria-expanded={isOpen}
                        aria-label={`${isOpen ? "Hide" : "Show"} consumption for ${u.name}`}
                        className="flex size-9 shrink-0 cursor-pointer items-center justify-center rounded-full bg-zinc-950/5 text-xs font-semibold text-zinc-600 transition-transform duration-200 hover:bg-zinc-950/10 dark:bg-white/10 dark:text-zinc-300 dark:hover:bg-white/20"
                      >
                        {u.name.split(" ").map((p) => p[0]).slice(0, 2).join("").toUpperCase()}
                      </button>
                      <span className="min-w-0 flex-1">
                        <span className="flex items-center gap-2">
                          <span className="truncate text-sm font-medium">{u.name}</span>
                          {isSelf && <span className="text-xs text-zinc-400">(you)</span>}
                        </span>
                        <span className="block truncate text-xs text-zinc-500 dark:text-zinc-400">{u.email}</span>
                      </span>
                      <Badge className="hidden sm:inline-flex capitalize">
                        {u.role === "org_admin" && <ShieldCheck className="size-3" />}
                        {u.role === "org_super_admin" && <ShieldCheck className="size-3" />}
                        {u.role.replace(/_/g, " ")}
                      </Badge>
                      <button
                        onClick={() => toggleUser(u)}
                        className="cursor-pointer rounded-md p-1.5 text-zinc-400 transition-all duration-200 hover:bg-zinc-100 hover:text-zinc-600 dark:hover:bg-zinc-800 dark:hover:text-zinc-300"
                        aria-label={`${isOpen ? "Collapse" : "Expand"} ${u.name}`}
                      >
                        <ChevronDown className={`size-4 transition-transform duration-200 ${isOpen ? "rotate-180" : ""}`} />
                      </button>
                      {!isSelf && !isOrgSuperAdminRow && (
                        <>
                          <Button variant="ghost" size="sm" onClick={() => toggleRole(u)} title="Toggle between participant and org admin" className="cursor-pointer">
                            {u.role === "org_admin" ? "Demote" : "Promote"}
                          </Button>
                          <Button variant="ghost" size="sm" onClick={() => setResetUser(u)} title="Reset password" className="cursor-pointer">
                            <KeyRound className="size-4 text-zinc-400" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            className="size-8 text-zinc-400 hover:text-red-600 dark:hover:text-red-400 cursor-pointer"
                            aria-label={`Remove ${u.name}`}
                            onClick={() => removeUser(u)}
                          >
                            <Trash2 className="size-4" />
                          </Button>
                        </>
                      )}
                    </div>
                    {isOpen && (
                      <div className="animate-in fade-in slide-in-from-top-1 duration-200 ease-out-soft border-t border-zinc-100 bg-zinc-50/50 px-4 py-5 dark:border-zinc-800/70 dark:bg-zinc-800/40 sm:px-6">
                        <p className="mb-3 text-xs font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
                          {u.name}&apos;s consumption · {presetLabel.toLowerCase()}
                        </p>
                        {detailLoading === u.id && userDetail[u.id] === undefined ? (
                          <div className="flex items-center justify-center py-8">
                            <Loader2 className="size-5 animate-spin text-zinc-400" />
                          </div>
                        ) : (
                          <ConsumptionPanel data={userDetail[u.id] ?? null} loading={false} compact />
                        )}
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
          {!loading && !error && data && data.total > PAGE_SIZE && (
            <div className="flex items-center justify-between border-t border-zinc-200/70 px-4 py-3 dark:border-zinc-800/70">
              <p className="text-sm text-zinc-500 dark:text-zinc-400">{data.total} members</p>
              <div className="flex items-center gap-2">
                <Button variant="outline" size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)} className="cursor-pointer disabled:cursor-not-allowed">
                  <ChevronLeft className="size-4" />
                  Prev
                </Button>
                <span className="px-2 text-sm tabular-nums text-zinc-600 dark:text-zinc-300">
                  {page} of {totalPages}
                </span>
                <Button variant="outline" size="sm" disabled={page >= totalPages} onClick={() => setPage(page + 1)} className="cursor-pointer disabled:cursor-not-allowed">
                  Next
                  <ChevronRight className="size-4" />
                </Button>
              </div>
            </div>
          )}
        </div>
      </section>

      <AddUserDialog
        open={addOpen}
        orgId={orgId}
        onClose={() => setAddOpen(false)}
        onCreated={() => {
          load(page, search);
          loadOrgStats();
        }}
      />

      <Dialog open={resetUser !== null} onOpenChange={(o) => { if (!o) { setResetUser(null); setCreds(null); } }}>
        {resetUser && (
          <>
            <DialogHeader>
              <DialogTitle>Reset credentials</DialogTitle>
              <DialogDescription>
                {creds
                  ? "New credentials. Shown only once."
                  : `Generate a new password for ${resetUser.name}. Their current password stops working immediately.`}
              </DialogDescription>
            </DialogHeader>
            <DialogClose onClose={() => { setResetUser(null); setCreds(null); }} />
            {creds ? (
              <div className="space-y-4">
                <div className="rounded-xl bg-zinc-50 px-4 py-3 dark:bg-zinc-800/50">
                  <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">Email</p>
                  <p className="mt-0.5 text-sm font-medium">{creds.email}</p>
                </div>
                <div className="rounded-xl bg-zinc-50 px-4 py-3 dark:bg-zinc-800/50">
                  <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">Temporary password</p>
                  <p className="mt-0.5 flex items-center gap-2 font-mono text-sm font-medium">
                    {creds.temporaryPassword}
                    <button
                      className="text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-200 cursor-pointer"
                      aria-label="Copy password"
                      onClick={async () => {
                        try { await navigator.clipboard.writeText(creds.temporaryPassword); } catch {}
                      }}
                    >
                      <Check className="size-4" />
                    </button>
                  </p>
                </div>
                <div className="flex justify-end">
                  <Button onClick={() => { setResetUser(null); setCreds(null); }} className="cursor-pointer">Done</Button>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <p className="rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
                  This replaces the existing password. There is no undo.
                </p>
                <div className="flex justify-end gap-2">
                  <Button variant="outline" onClick={() => setResetUser(null)} className="cursor-pointer">Cancel</Button>
                  <Button
                    onClick={async () => {
                      try {
                        const res = await apiFetch<{ email: string; temporaryPassword: string }>(
                          `/user/organization/${orgId}/users/${resetUser.id}/reset-credentials`,
                          { method: "POST" }
                        );
                        setCreds(res);
                      } catch {}
                    }}
                    className="cursor-pointer"
                  >
                    Reset credentials
                  </Button>
                </div>
              </div>
            )}
          </>
        )}
      </Dialog>
    </main>
  );
}

function AddUserDialog({
  open,
  orgId,
  onClose,
  onCreated,
}: {
  open: boolean;
  orgId: string;
  onClose: () => void;
  onCreated: () => void;
}) {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<"participant" | "org_admin">("participant");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (open) {
      setName("");
      setEmail("");
      setPassword("");
      setRole("participant");
      setError(null);
    }
  }, [open]);

  const submit = async () => {
    setSubmitting(true);
    setError(null);
    try {
      await apiFetch(`/user/organization/${orgId}/users`, {
        method: "POST",
        body: JSON.stringify({ name, email, password, role }),
      });
      onCreated();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create user");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle>Add user</DialogTitle>
        <DialogDescription>They log in with these credentials. Share the password securely.</DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        <div className="space-y-1.5">
          <Label htmlFor="au-name">Full name</Label>
          <Input id="au-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Ada Lovelace" />
        </div>
        <div className="space-y-1.5">
          <Label htmlFor="au-email">Email</Label>
          <Input id="au-email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="ada@company.com" />
        </div>
        <div className="space-y-1.5">
          <Label htmlFor="au-password">Temporary password</Label>
          <Input id="au-password" type="text" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="At least 8 characters" minLength={8} />
        </div>
        <div className="space-y-1.5">
          <Label>Role</Label>
          <div className="grid grid-cols-2 gap-2">
            {(["participant", "org_admin"] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setRole(r)}
                className={`rounded-lg border px-3 py-2 text-sm capitalize transition-colors cursor-pointer ${
                  role === r
                    ? "border-zinc-950 bg-zinc-950 text-zinc-50 dark:border-zinc-100 dark:bg-zinc-100 dark:text-zinc-950"
                    : "border-zinc-200 hover:bg-zinc-50 dark:border-zinc-700 dark:hover:bg-zinc-800"
                }`}
              >
                {r.replace("_", " ")}
              </button>
            ))}
          </div>
        </div>
        {error && (
          <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>
        )}
        <div className="flex justify-end gap-2 pt-1">
          <Button variant="outline" onClick={onClose} className="cursor-pointer">Cancel</Button>
          <Button onClick={submit} disabled={!name.trim() || !email.trim() || password.length < 8 || submitting} className="cursor-pointer disabled:cursor-not-allowed">
            {submitting && <Loader2 className="size-4 animate-spin" />}
            {submitting ? "Creating…" : "Create user"}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
