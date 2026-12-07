"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Loader2, Server, Plus, Save, Building2, ChevronDown, ChevronRight, Plug, Pencil, Trash2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { useAuth } from "@/lib/auth";
import { useToastHelpers } from "@/components/ui/toast";
import { RateLimitError } from "@/lib/rate-limit";
import { DropdownSelect } from "@/components/ui/dropdown-select";
import {
  GatewayEntry, ModelCatalogEntry, TaskChainEntry,
  fetchGateways, upsertGateway, fetchModels, upsertModel, updateModel, deleteModel, setModelAllowed,
  fetchOrganizations, fetchOrgTaskChains, setOrgTaskChain, deleteOrgTaskChain,
  deleteGateway,
} from "@/lib/ai-model-config";

/** Platform super admin: manage AI gateways, their models/prices, and the
 * per-gateway task chains (primary + 2 fallbacks per task). */
export default function AiGatewaysPage() {
  const user = useAuth();
  const { success, error: toastError } = useToastHelpers();

  const [gateways, setGateways] = useState<GatewayEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [models, setModels] = useState<Record<string, ModelCatalogEntry[]>>({});
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const openGatewayRef = useRef<string | null>(null);
  const [saving, setSaving] = useState<string | null>(null);
  // per-org model config
  const [orgs, setOrgs] = useState<{ id: string; name: string }[]>([]);
  const [selectedOrg, setSelectedOrg] = useState<string>("");
  const selectedOrgRef = useRef<string | null>(null);
  const [orgChains, setOrgChains] = useState<TaskChainEntry[]>([]);
  const [allModels, setAllModels] = useState<ModelCatalogEntry[]>([]);

  const isSuperAdmin = user?.role === "super_admin";

  const load = useCallback(async () => {
    try {
      const gws = await fetchGateways();
      setGateways(gws.gateways ?? []);
      const first = (gws.gateways ?? [])[0];
      if (first && !openGatewayRef.current) {
        openGatewayRef.current = first.id;
      }
    } catch (e) {
      toastError("Failed to load gateways", e instanceof Error ? e.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  }, [toastError]);

  useEffect(() => {
    if (!isSuperAdmin) return;
    let alive = true;
    (async () => {
      try {
        const gws = await fetchGateways();
        if (!alive) return;
        setGateways(gws.gateways ?? []);
        const res = await fetchOrganizations();
        if (!alive) return;
        const list = res.organizations ?? [];
        setOrgs(list.map((o) => ({ id: String(o.id), name: o.name })));
        if (list.length && !selectedOrgRef.current) {
          selectedOrgRef.current = String(list[0].id);
          setSelectedOrg(String(list[0].id));
        }
      } catch (e) {
        if (!alive) return;
        toastError("Failed to load gateways", e instanceof Error ? e.message : "Unknown error");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => { alive = false; };
  }, [isSuperAdmin]);

  const loadGatewayDetail = async (gatewayId: string) => {
    setModels((prev) => ({ ...prev, [gatewayId]: prev[gatewayId] ?? [] as ModelCatalogEntry[] }));
    try {
      const m = await fetchModels(gatewayId, true);
      setModels((prev) => ({ ...prev, [gatewayId]: m.models ?? [] }));
    } catch (e) {
      toastError("Failed to load gateway detail", e instanceof Error ? e.message : "Unknown error");
    }
  };

  const loadOrgChains = useCallback(async (orgId: string) => {
    if (!orgId) return;
    try {
      const [t, gws] = await Promise.all([fetchOrgTaskChains(orgId), fetchGateways()]);
      const modelLists = await Promise.all(
        (gws.gateways ?? []).map((g) => fetchModels(g.id).then((r) =>
          (r.models ?? []).map((m) => ({ ...m, gatewayName: g.displayName })))));
      setAllModels(modelLists.flat());
      setOrgChains(t.tasks ?? []);
    } catch (e) {
      toastError("Failed to load org config", e instanceof Error ? e.message : "Unknown error");
    }
  }, []);

  useEffect(() => {
    if (!isSuperAdmin || !selectedOrg) return;
    let alive = true;
    (async () => {
      await loadOrgChains(selectedOrg);
      if (!alive) return;
    })();
    return () => { alive = false; };
  }, [isSuperAdmin, selectedOrg, loadOrgChains]);

  const toggleGateway = (gatewayId: string) => {
    const next = !expanded[gatewayId];
    setExpanded((prev) => ({ ...prev, [gatewayId]: next }));
    if (next) loadGatewayDetail(gatewayId);
  };

  const run = async (key: string, fn: () => Promise<unknown>, done: string) => {
    setSaving(key);
    try {
      await fn();
      success(done);
      await load();
    } catch (e) {
      if (e instanceof RateLimitError) {
        toastError("Rate limited", `Try again in ${e.retryAfterSeconds}s`);
      } else {
        toastError("Failed", e instanceof Error ? e.message : "Unknown error");
      }
    } finally {
      setSaving(null);
    }
  };

  if (!user) {
    return <main className="flex flex-1 items-center justify-center"><Loader2 className="size-6 animate-spin text-zinc-400" /></main>;
  }
  if (!isSuperAdmin) {
    return (
      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-10">
        <div className="rounded-lg border border-zinc-200 bg-white p-6 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
          <h1 className="text-lg font-semibold">AI Gateways</h1>
          <p className="mt-2 text-sm text-zinc-500">
            Only platform super admins can manage AI gateways and model configuration.
          </p>
        </div>
      </main>
    );
  }

  return (
    <main className="mx-auto w-full max-w-5xl flex-1 animate-in fade-in duration-300 px-4 py-10">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2.5 text-2xl font-semibold tracking-tight">
            <Plug className="size-6 text-zinc-400" />
            AI Gateways
          </h1>
          <p className="mt-1 text-sm text-zinc-500">
            Configure gateways (URL + API key), their model catalogs and prices,
            and the per-gateway task chains used for every AI call.
          </p>
          <div className="mt-2 rounded-md border border-blue-200 bg-blue-50 px-3 py-2 text-xs text-blue-800 dark:border-blue-800 dark:bg-blue-950 dark:text-blue-200">
            Only <strong>OpenAI-compatible</strong> gateways should be configured.
            Embedding model used: <code>Qwen/Qwen3-Embedding-8B</code>.
          </div>
        </div>
        <NewGatewayButton onSaved={load} run={run} saving={saving} />
      </div>

      {loading ? (
        <div className="flex justify-center py-24"><Loader2 className="size-6 animate-spin text-zinc-400" /></div>
      ) : (
        <div className="mt-8 space-y-4">
          {gateways.map((g) => (
            <div key={g.id} className="overflow-hidden rounded-lg border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
              <button
                type="button"
                className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-zinc-50/50/50 dark:hover:bg-zinc-800/50"
                onClick={() => toggleGateway(g.id)}
                aria-expanded={!!expanded[g.id]}
              >
                {expanded[g.id] ? <ChevronDown className="size-4 text-zinc-400" /> : <ChevronRight className="size-4 text-zinc-400" />}
                <Server className="size-4 text-zinc-400" />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium">{g.displayName} <span className="text-xs text-zinc-500">({g.name})</span></div>
                  <div className="text-xs text-zinc-500">{g.baseUrl ?? "no base URL"}</div>
                </div>
                {g.isDefault && <Badge>default</Badge>}
                <Badge className={g.hasApiKey ? "" : "opacity-70"}>
                  {g.hasApiKey ? "key configured" : "no API key"}
                </Badge>
              </button>
              {expanded[g.id] && (
                <GatewayDetail gateway={g} detail={models[g.id]}
                               onRefresh={load}
                               onDetailChanged={async () => {
                                 await loadGatewayDetail(g.id);
                                 if (selectedOrg) await loadOrgChains(selectedOrg);
                               }}
                               run={run} saving={saving} />
              )}
            </div>
          ))}
        </div>
      )}

      <OrgModelConfigSection
        orgs={orgs}
        selectedOrg={selectedOrg}
        onSelectOrg={(id) => { selectedOrgRef.current = id; setSelectedOrg(id); }}
        chains={orgChains}
        allModels={allModels}
        run={run}
        saving={saving}
        onChanged={() => loadOrgChains(selectedOrg)}
      />
    </main>
  );
}

// ---------------------------------------------------------------- org model config

function OrgModelConfigSection({ orgs, selectedOrg, onSelectOrg, chains, allModels, run, saving, onChanged }: {
  orgs: { id: string; name: string }[];
  selectedOrg: string;
  onSelectOrg: (id: string) => void;
  chains: TaskChainEntry[];
  allModels: (ModelCatalogEntry & { gatewayName?: string })[];
  run: (key: string, fn: () => Promise<unknown>, done: string) => Promise<void>;
  saving: string | null;
  onChanged: () => Promise<void>;
}) {
  return (
    <section className="mt-10">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-lg font-semibold tracking-tight">
            <Building2 className="size-4.5 text-zinc-400" />
            Organization model config
          </h2>
          <p className="mt-0.5 text-sm text-zinc-500">
            Per-org task chains · orgs without an override use the global chains.
          </p>
        </div>
        <DropdownSelect
          className="w-56"
          ariaLabel="Select organization"
          value={selectedOrg}
          options={orgs.map((o) => ({ value: o.id, label: o.name }))}
          onChange={onSelectOrg}
          placeholder="Select organization…"
        />
      </div>
      {!selectedOrg ? (
        <p className="text-sm text-zinc-500">No organizations yet.</p>
      ) : (
        <div className="space-y-3">
          {(chains.length ? chains : [
            { task: "generation", source: "global", chain: [] },
            { task: "routing", source: "global", chain: [] },
            { task: "light", source: "global", chain: [] },
          ]).map((t) => (
            <OrgTaskChainRow key={t.task} orgId={selectedOrg} task={t} allModels={allModels}
                             run={run} saving={saving} onChanged={onChanged} />
          ))}
        </div>
      )}
    </section>
  );
}

function OrgTaskChainRow({ orgId, task, allModels, run, saving, onChanged }: {
  orgId: string;
  task: TaskChainEntry;
  allModels: (ModelCatalogEntry & { gatewayName?: string })[];
  run: (key: string, fn: () => Promise<unknown>, done: string) => Promise<void>;
  saving: string | null;
  onChanged: () => Promise<void>;
}) {
  const key = `orgtask:${orgId}:${task.task}`;
  const chain = task.chain.filter(Boolean) as { model: string; gateway?: string | null }[];
  // Models served by MORE than one gateway get the gateway appended to their
  // label — so two entries with the same model name are distinguishable.
  const byModel = new Map<string, Set<string>>();
  for (const m of allModels) {
    if (!byModel.has(m.model)) byModel.set(m.model, new Set());
    byModel.get(m.model)!.add(m.gatewayName ?? "unknown");
  }
  const duplicated = new Set([...byModel.entries()].filter(([, gws]) => gws.size > 1).map(([m]) => m));
  const pickFor = (layerIndex: number, modelId: string) => {
    const idAt = (j: number) => {
      const current = chain[j];
      if (!current) return null;
      return allModels.find((m) => m.model === current.model)?.id ?? null;
    };
    const ids = [idAt(0), idAt(1), idAt(2)];
    ids[layerIndex] = modelId;
    run(key, async () => {
      await setOrgTaskChain(orgId, {
        task: task.task,
        primaryModelId: ids[0] ?? modelId,
        fallback1ModelId: ids[1],
        fallback2ModelId: ids[2],
      });
      await onChanged();
    }, "Org task chain saved");
  };

  return (
    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2.5 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
      <Badge>{task.task}</Badge>
      <Badge className={task.source === "org" ? "" : "opacity-70"}>
        {task.source === "org" ? "org override" : "global default"}
      </Badge>
      {(["primary", "fallback 1", "fallback 2"] as const).map((label, i) => {
        const current = chain[i];
        return (
          <DropdownSelect
            key={label}
            className="w-52"
            ariaLabel={`${label} model for ${task.task}`}
            value={current?.model ?? ""}
            placeholder={`${label}: ${current?.model ?? "—"}`}
            options={allModels
              .filter((m) => {
                const other = chain[(i + 1) % 3]?.model === m.model
                  || chain[(i + 2) % 3]?.model === m.model;
                return !other || m.model === current?.model;
              })
              .map((m) => ({
                value: m.id,
                label: duplicated.has(m.model) ? `${m.displayName} · ${m.gatewayName}` : m.displayName,
                hint: `${m.model} · ${m.gatewayName ?? "unknown gateway"}`,
              }))}
            onChange={(modelId) => pickFor(i, modelId)}
          />
        );
      })}
      {task.source === "org" && (
        <Button size="sm" variant="ghost"
                onClick={() => run(`rm:${key}`, async () => {
                  await deleteOrgTaskChain(orgId, task.task);
                  await onChanged();
                }, "Reverted to global chain")}>
          Use global
        </Button>
      )}
      {saving === key && <Loader2 className="size-4 animate-spin text-zinc-400" />}
    </div>
  );
}

// ---------------------------------------------------------------- gateway detail

function GatewayDetail({ gateway, detail, onRefresh, onDetailChanged, run, saving }: {
  gateway: GatewayEntry;
  detail?: ModelCatalogEntry[];
  onRefresh: () => Promise<void>;
  onDetailChanged: () => Promise<void>;
  run: (key: string, fn: () => Promise<unknown>, done: string) => Promise<void>;
  saving: string | null;
}) {
  const [editing, setEditing] = useState(false);
  const [editingModel, setEditingModel] = useState<ModelCatalogEntry | null>(null);
  const [modelForm, setModelForm] = useState<{
    model: string;
    displayName: string;
    modality: "chat" | "embedding";
    inputPerM: string;
    outputPerM: string;
    allowed: boolean;
    active: boolean;
  }>({
    model: "",
    displayName: "",
    modality: "chat",
    inputPerM: "",
    outputPerM: "",
    allowed: true,
    active: true,
  });
  const [form, setForm] = useState({
    displayName: gateway.displayName,
    baseUrl: gateway.baseUrl ?? "",
    apiKey: "",
    isDefault: gateway.isDefault,
  });
  const editKey = `gateway-edit:${gateway.id}`;
  const modelEditKey = editingModel ? `model-edit:${editingModel.id}` : "";
  const inputPrice = Number(modelForm.inputPerM);
  const outputPrice = Number(modelForm.outputPerM);
  const modelFormValid = Boolean(
    modelForm.model.trim()
    && modelForm.displayName.trim()
    && modelForm.inputPerM !== ""
    && modelForm.outputPerM !== ""
    && Number.isFinite(inputPrice)
    && inputPrice >= 0
    && Number.isFinite(outputPrice)
    && outputPrice >= 0,
  );

  const startEditingModel = (model: ModelCatalogEntry) => {
    setEditingModel(model);
    setModelForm({
      model: model.model,
      displayName: model.displayName,
      modality: model.modality === "embedding" ? "embedding" : "chat",
      inputPerM: String(model.inputPerM ?? 0),
      outputPerM: String(model.outputPerM ?? 0),
      allowed: model.allowed,
      active: model.active,
    });
  };

  const saveModel = async () => {
    if (!editingModel || !modelFormValid) return;
    const current = editingModel;
    await run(modelEditKey, async () => {
      await updateModel(gateway.id, current.id, {
        model: modelForm.model.trim(),
        displayName: modelForm.displayName.trim(),
        modality: modelForm.modality,
        inputPerM: inputPrice,
        outputPerM: outputPrice,
        allowed: modelForm.allowed,
        active: modelForm.active,
      });
      setEditingModel(null);
      await onDetailChanged();
    }, "Model updated");
  };

  const removeModel = async (model: ModelCatalogEntry) => {
    if (!window.confirm(`Delete "${model.displayName}" from ${gateway.displayName}?`)) return;
    await run(`model-delete:${model.id}`, async () => {
      await deleteModel(gateway.id, model.id);
      await onDetailChanged();
    }, "Model deleted");
  };

  const saveGateway = async () => {
    await run(editKey, async () => {
      await upsertGateway({
        name: gateway.name,
        displayName: form.displayName.trim(),
        baseUrl: form.baseUrl.trim() || undefined,
        apiKey: form.apiKey.trim() || undefined,   // omitted → keeps the stored key
        isDefault: form.isDefault,
      });
      setEditing(false);
      await onRefresh();
    }, "Gateway updated");
  };

  return (
    <div className="border-t border-zinc-100 px-4 py-4 dark:border-zinc-800">
      {/* gateway settings */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-medium uppercase tracking-wide text-zinc-500">Gateway settings</h3>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="ghost" onClick={() => setEditing((v) => !v)}>
            {editing ? "Cancel" : "Edit"}
          </Button>
          <Button size="sm" variant="ghost"
                  className="text-rose-600 hover:text-rose-700 dark:text-rose-400"
                  onClick={() => run(`gw-del:${gateway.id}`, async () => {
                    await deleteGateway(gateway.id);
                    await onRefresh();
                  }, "Gateway deleted")}>
            Delete
          </Button>
        </div>
      </div>
      {editing ? (
        <div className="flex flex-wrap items-end gap-2 rounded-lg border border-zinc-200 p-3 dark:border-zinc-800 dark:border-zinc-700">
          <div><Label className="text-[11px]">Display name</Label><Input className="w-40" value={form.displayName} onChange={(e) => setForm({ ...form, displayName: e.target.value })} /></div>
          <div><Label className="text-[11px]">Base URL</Label><Input className="w-56" value={form.baseUrl} onChange={(e) => setForm({ ...form, baseUrl: e.target.value })} placeholder="https://api.example.com/v1" /></div>
          <div><Label className="text-[11px]">API key {gateway.hasApiKey ? "(leave blank to keep)" : ""}</Label><Input className="w-48" type="password" value={form.apiKey} onChange={(e) => setForm({ ...form, apiKey: e.target.value })} placeholder={gateway.hasApiKey ? "•••••• stored" : "sk-…"} /></div>
          <label className="flex items-center gap-1.5 pb-2 text-xs text-zinc-600 dark:text-zinc-400">
            <input type="checkbox" checked={form.isDefault} onChange={(e) => setForm({ ...form, isDefault: e.target.checked })} />
            Default gateway
          </label>
          <Button size="sm" disabled={saving === editKey} onClick={saveGateway}>
            {saving === editKey ? <Loader2 className="size-4 animate-spin" /> : <Save className="size-4" />} Save
          </Button>
        </div>
      ) : null}

      {/* models table */}
      <h3 className="mb-2 text-xs font-medium uppercase tracking-wide text-zinc-500">Models &amp; prices (USD per 1M tokens)</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="text-left text-zinc-500">
            <tr>
              <th className="py-1">Model</th><th className="py-1">Type</th>
              <th className="py-1 text-right">Input $/1M</th><th className="py-1 text-right">Output $/1M</th>
              <th className="py-1 text-center">Allowed</th><th className="py-1 text-center">Active</th>
              <th className="py-1 text-right">Actions</th>
            </tr>
          </thead>
          <tbody>
            {(detail ?? []).map((m) => (
              <tr key={m.id} className="border-t border-zinc-100 dark:border-zinc-800">
                {editingModel?.id === m.id ? (
                  <>
                    <td className="py-1.5">
                      <Input aria-label="Model ID" className="min-w-40" value={modelForm.model}
                             onChange={(e) => setModelForm({ ...modelForm, model: e.target.value })} />
                      <Input aria-label="Display name" className="mt-1 min-w-40" value={modelForm.displayName}
                             onChange={(e) => setModelForm({ ...modelForm, displayName: e.target.value })} />
                    </td>
                    <td className="py-1.5">
                      <select aria-label="Model type" className="rounded-md border border-zinc-200 bg-white px-2 py-1 dark:border-zinc-700 dark:bg-zinc-800"
                              value={modelForm.modality}
                              onChange={(e) => {
                                const value = e.target.value;
                                if (value === "chat" || value === "embedding") {
                                  setModelForm({ ...modelForm, modality: value });
                                }
                              }}>
                        <option value="chat">chat</option>
                        <option value="embedding">embedding</option>
                      </select>
                    </td>
                    <td className="py-1.5">
                      <Input aria-label="Input price per million" className="ml-auto w-24 text-right"
                             type="number" min="0" step="any" value={modelForm.inputPerM}
                             onChange={(e) => setModelForm({ ...modelForm, inputPerM: e.target.value })} />
                    </td>
                    <td className="py-1.5">
                      <Input aria-label="Output price per million" className="ml-auto w-24 text-right"
                             type="number" min="0" step="any" value={modelForm.outputPerM}
                             onChange={(e) => setModelForm({ ...modelForm, outputPerM: e.target.value })} />
                    </td>
                    <td className="py-1.5 text-center">
                      <input aria-label="Model allowed" type="checkbox" checked={modelForm.allowed}
                             onChange={(e) => setModelForm({ ...modelForm, allowed: e.target.checked })} />
                    </td>
                    <td className="py-1.5 text-center">
                      <input aria-label="Model active" type="checkbox" checked={modelForm.active}
                             onChange={(e) => setModelForm({ ...modelForm, active: e.target.checked })} />
                    </td>
                    <td className="py-1.5 text-right">
                      <div className="flex justify-end gap-1">
                        <Button size="sm" disabled={!modelFormValid || saving === modelEditKey}
                                onClick={saveModel}>
                          {saving === modelEditKey ? <Loader2 className="size-4 animate-spin" /> : <Save className="size-4" />}
                          Save
                        </Button>
                        <Button size="sm" variant="ghost" disabled={saving === modelEditKey}
                                onClick={() => setEditingModel(null)}>Cancel</Button>
                      </div>
                    </td>
                  </>
                ) : (
                  <>
                    <td className="py-1.5"><span className="font-medium">{m.displayName}</span> <span className="text-zinc-500">{m.model}</span></td>
                    <td className="py-1.5">{m.modality}</td>
                    <td className="py-1.5 text-right tabular-nums">{m.inputPerM?.toFixed(2)}</td>
                    <td className="py-1.5 text-right tabular-nums">{m.outputPerM?.toFixed(2)}</td>
                    <td className="py-1.5 text-center">
                      <button
                        type="button"
                        className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${m.allowed ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300" : "bg-zinc-200 text-zinc-600 dark:text-zinc-400"}`}
                        onClick={() => run(`allowed:${m.id}`, () => setModelAllowed(m.id, !m.allowed), m.allowed ? "Model disallowed" : "Model allowed").then(onDetailChanged)}
                      >
                        {m.allowed ? "allowed" : "blocked"}
                      </button>
                    </td>
                    <td className="py-1.5 text-center">
                      <Badge className={m.active ? "" : "opacity-60"}>{m.active ? "active" : "inactive"}</Badge>
                    </td>
                    <td className="py-1.5 text-right">
                      <div className="flex justify-end gap-1">
                        <Button type="button" size="sm" variant="ghost" title={`Edit ${m.displayName}`}
                                aria-label={`Edit ${m.displayName}`} disabled={saving !== null}
                                onClick={() => startEditingModel(m)}>
                          <Pencil className="size-3.5" />
                        </Button>
                        <Button type="button" size="sm" variant="ghost" title={`Delete ${m.displayName}`}
                                aria-label={`Delete ${m.displayName}`} disabled={saving !== null}
                                className="text-rose-600 hover:text-rose-700 dark:text-rose-400"
                                onClick={() => removeModel(m)}>
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <AddModelRow gatewayId={gateway.id} run={run} saving={saving} onDetailChanged={onDetailChanged} />

    </div>
  );
}

// ---------------------------------------------------------------- add model row

function AddModelRow({ gatewayId, run, saving, onDetailChanged }: {
  gatewayId: string;
  run: (key: string, fn: () => Promise<unknown>, done: string) => Promise<void>;
  saving: string | null;
  onDetailChanged: () => Promise<void>;
}) {
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ model: "", displayName: "", inputPerM: "", outputPerM: "" });

  const submit = async () => {
    await run(`model:${gatewayId}`, async () => {
      await upsertModel(gatewayId, {
        model: form.model.trim(),
        displayName: form.displayName.trim() || form.model.trim(),
        modality: "chat",
        inputPerM: Number(form.inputPerM),
        outputPerM: Number(form.outputPerM),
        allowed: true,
      });
      setForm({ model: "", displayName: "", inputPerM: "", outputPerM: "" });
      setOpen(false);
      await onDetailChanged();
    }, "Model added");
  };

  if (!open) {
    return (
      <Button variant="outline" size="sm" className="mt-2" onClick={() => setOpen(true)}>
        <Plus className="size-3.5" /> Add model
      </Button>
    );
  }
  return (
    <div className="mt-2 flex flex-wrap items-end gap-2 rounded-lg border border-zinc-200 p-3 dark:border-zinc-800 dark:border-zinc-700">
      <div><Label className="text-[11px]">Model ID</Label><Input className="w-48" value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })} placeholder="vendor/model-name" /></div>
      <div><Label className="text-[11px]">Display name</Label><Input className="w-40" value={form.displayName} onChange={(e) => setForm({ ...form, displayName: e.target.value })} placeholder="Shown in UI" /></div>
      <div><Label className="text-[11px]">Input $/1M</Label><Input className="w-24" inputMode="decimal" value={form.inputPerM} onChange={(e) => setForm({ ...form, inputPerM: e.target.value })} placeholder="0.10" /></div>
      <div><Label className="text-[11px]">Output $/1M</Label><Input className="w-24" inputMode="decimal" value={form.outputPerM} onChange={(e) => setForm({ ...form, outputPerM: e.target.value })} placeholder="0.30" /></div>
      <Button size="sm" disabled={!form.model || saving === `model:${gatewayId}`} onClick={submit}>
        {saving === `model:${gatewayId}` ? <Loader2 className="size-4 animate-spin" /> : <Save className="size-4" />} Save
      </Button>
      <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
    </div>
  );
}

// ---------------------------------------------------------------- task chain row

// ---------------------------------------------------------------- new gateway dialog

function NewGatewayButton({ onSaved, run, saving }: {
  onSaved: () => Promise<void>;
  run: (key: string, fn: () => Promise<unknown>, done: string) => Promise<void>;
  saving: string | null;
}) {
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ name: "", displayName: "", baseUrl: "", apiKey: "" });
  const key = "gateway:new";

  return open ? (
    <div className="flex flex-wrap items-end gap-2 rounded-lg border border-zinc-200 p-3 dark:border-zinc-800 dark:border-zinc-700">
      <div><Label className="text-[11px]">Name (id)</Label><Input className="w-36" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="openrouter" /></div>
      <div><Label className="text-[11px]">Display name</Label><Input className="w-40" value={form.displayName} onChange={(e) => setForm({ ...form, displayName: e.target.value })} placeholder="OpenRouter" /></div>
      <div><Label className="text-[11px]">Base URL</Label><Input className="w-56" value={form.baseUrl} onChange={(e) => setForm({ ...form, baseUrl: e.target.value })} placeholder="https://openrouter.ai/api/v1" /></div>
      <div><Label className="text-[11px]">API key</Label><Input className="w-48" type="password" value={form.apiKey} onChange={(e) => setForm({ ...form, apiKey: e.target.value })} placeholder="sk-or-…" /></div>
      <Button size="sm" disabled={!form.name || saving === key} onClick={async () => {
        await run(key, async () => {
          await upsertGateway({
            name: form.name.trim(), displayName: form.displayName.trim() || form.name.trim(),
            baseUrl: form.baseUrl.trim() || undefined,
            apiKey: form.apiKey.trim() || undefined,
          });
          setForm({ name: "", displayName: "", baseUrl: "", apiKey: "" });
          setOpen(false);
          await onSaved();
        }, "Gateway saved");
      }}>
        {saving === key ? <Loader2 className="size-4 animate-spin" /> : <Save className="size-4" />} Save
      </Button>
      <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
    </div>
  ) : (
    <Button onClick={() => setOpen(true)}><Plus className="size-4" /> Add gateway</Button>
  );
}
