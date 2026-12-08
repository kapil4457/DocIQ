"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Loader2, Plug, ToggleLeft, ToggleRight, Copy, Check, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useAuthState } from "@/lib/auth";
import { apiFetch } from "@/lib/api";
import { useToastHelpers } from "@/components/ui/toast";

interface McpSettings {
  config: string | Record<string, unknown> | null;
  enabled: boolean;
  tool_calling?: boolean;
  embeddings_synced?: boolean;
}

const SAMPLE_CONFIG = `{
  "mcpServers": {
    "my-server": {
      "url": "https://mcp.example.com/mcp",
      "headers": {
        "Authorization": "Bearer <token>"
      }
    }
  }
}`;

function pretty(config: McpSettings["config"]): string {
  if (!config) return "";
  if (typeof config === "string") return config;
  return JSON.stringify(config, null, 2);
}

/** Minimal client-side pre-check so obvious mistakes surface before the
 * round-trip; the server re-validates authoritatively. */
function clientValidate(text: string): string | null {
  if (!text.trim()) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (e) {
    return `Not valid JSON: ${(e as Error).message}`;
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return "Config must be a JSON object with an 'mcpServers' key.";
  }
  const servers = (parsed as Record<string, unknown>)["mcpServers"];
  if (typeof servers !== "object" || servers === null || Array.isArray(servers)) {
    return "'mcpServers' must be an object mapping server names to server definitions.";
  }
  for (const [name, def] of Object.entries(servers as Record<string, unknown>)) {
    if (typeof def !== "object" || def === null) return `Server "${name}" must be an object.`;
    const d = def as Record<string, unknown>;
    if (d.command !== undefined || d.args !== undefined) {
      return `Server "${name}" uses a stdio transport (command/args). DocuSama supports remote HTTP/SSE servers only — use "url" instead.`;
    }
    if (typeof d.url !== "string" || !/^https?:\/\//i.test(d.url)) {
      return `Server "${name}" must define a "url" starting with http:// or https://.`;
    }
  }
  return null;
}

export default function SettingsPage() {
  const { user, ready } = useAuthState();
  const router = useRouter();
  const { success, error: toastError } = useToastHelpers();

  const [text, setText] = useState("");
  const [enabled, setEnabled] = useState(false);
  const [hasConfig, setHasConfig] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [toggling, setToggling] = useState(false);
  const [toolCalling, setToolCalling] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (ready && !user) router.replace("/login");
  }, [ready, user, router]);

  const load = useCallback(async () => {
    if (!user) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<McpSettings>("/user/mcp/config");
      setText(pretty(res.config));
      setEnabled(res.enabled);
      setHasConfig(res.config !== null);
      setToolCalling(res.tool_calling ?? true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load MCP settings");
    } finally {
      setLoading(false);
    }
  }, [user]);

  useEffect(() => {
    load();
  }, [load]);

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const body = text.trim() ? { config: text } : { config: null };
      const res = await apiFetch<McpSettings>("/user/mcp/config", {
        method: "PUT",
        body: JSON.stringify(body),
      });
      setText(pretty(res.config));
      setEnabled(res.enabled);
      setHasConfig(res.config !== null);
      setToolCalling(res.tool_calling ?? true);
      if (res.config && res.embeddings_synced === false) {
        toastError(
          "Saved, but tool preparation failed",
          "Your configuration is stored. Re-toggle Tool Calling to retry preparing the tools.",
        );
      } else {
        success("MCP configuration saved", res.config ? "Servers will be available in your conversations." : undefined);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save MCP config");
    } finally {
      setSaving(false);
    }
  };

  const [togglingToolCalling, setTogglingToolCalling] = useState(false);
  const toggleToolCalling = async (next: boolean) => {
    setTogglingToolCalling(true);
    setError(null);
    try {
      const res = await apiFetch<McpSettings>("/user/mcp/tool-calling", {
        method: "PUT",
        body: JSON.stringify({ enabled: next }),
      });
      setToolCalling(res.tool_calling ?? next);
      success(
        next
          ? "Tool calling enabled — enhanced answers with tools."
          : "Tool calling disabled — fast pipeline answers.",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update tool calling");
    } finally {
      setTogglingToolCalling(false);
    }
  };

  const toggle = async (next: boolean) => {
    setToggling(true);
    setError(null);
    try {
      const res = await apiFetch<McpSettings>("/user/mcp/enabled", {
        method: "PUT",
        body: JSON.stringify({ enabled: next }),
      });
      setEnabled(res.enabled);
      setToolCalling(res.tool_calling ?? true);
      success(
        res.enabled
          ? (res.embeddings_synced === false
              ? "Enabled, but tool preparation failed — re-toggle to retry."
              : "Tool calling enabled — your integrations are ready.")
          : "Tool calling disabled — answers now use the fast pipeline.",
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update MCP usage");
    } finally {
      setToggling(false);
    }
  };

  if (!ready || !user) {
    return (
      <main className="flex flex-1 items-center justify-center">
        <Loader2 className="size-6 animate-spin text-zinc-400" />
      </main>
    );
  }

  const clientError = clientValidate(text);

  return (
    <main className="mx-auto w-full max-w-3xl flex-1 animate-in fade-in duration-300 px-4 py-10">
      <div className="flex items-center gap-2.5">
        <h1 className="text-2xl font-semibold tracking-tight">Settings</h1>
      </div>
      <p className="mt-1 text-sm text-zinc-500">
        Tool calling and personal integrations for your account.
      </p>

      <section className="mt-6 rounded-2xl border border-zinc-200/70 bg-white p-5 shadow-sm dark:border-zinc-800/70 dark:bg-zinc-800 dark:border-zinc-700">
        <h2 className="flex items-center gap-2 text-base font-semibold">
          <Sparkles className="size-4 text-zinc-400" />
          Tool calling
        </h2>
        <p className="mt-1 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
          {toolCalling
            ? "Enhanced answers: Dox decides when to search, query workspace records, compare versions, or use your integrations. Slower but smarter."
            : "Fast answers: direct retrieval and generation. Document search still works; tool-based features (integrations, records, version comparison) are unavailable."}
        </p>
        <button
          onClick={() => toggleToolCalling(!toolCalling)}
          disabled={togglingToolCalling}
          aria-pressed={toolCalling}
          className={`mt-3 flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed ${
            toolCalling
              ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-400"
              : "border-zinc-200 bg-zinc-50 text-zinc-500 hover:bg-zinc-100 dark:border-zinc-700/60 dark:hover:bg-zinc-800 dark:bg-zinc-800/50"
          }`}
        >
          {togglingToolCalling ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : toolCalling ? (
            <ToggleRight className="size-4" />
          ) : (
            <ToggleLeft className="size-4" />
          )}
          {togglingToolCalling ? "Switching…" : toolCalling ? "Tool calling on" : "Tool calling off"}
        </button>
      </section>

      <section className="mt-8 overflow-hidden rounded-2xl border border-zinc-200/70 bg-white shadow-sm dark:border-zinc-800/70 dark:bg-zinc-800 dark:border-zinc-700">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 px-5 py-4 dark:border-zinc-800/70">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold">
              <Plug className="size-4 text-zinc-400" />
              Integrations (MCP servers)
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Connect remote MCP (Model Context Protocol) servers. Their tools become
              available to Dox in all your conversations, across every workspace.
              Saving or toggling prepares the tool catalogue (a brief spinner —
              stay on this page until it completes).
            </p>
          </div>
          <button
            onClick={() => toggle(!enabled)}
            disabled={toggling || !hasConfig}
            aria-pressed={enabled}
            className={`flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed ${
              enabled
                ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-400"
                : "border-zinc-200 bg-zinc-50 text-zinc-500 hover:bg-zinc-100 dark:border-zinc-700/60 dark:hover:bg-zinc-800 dark:bg-zinc-800/50"
            }`}
            title={!hasConfig ? "Save a configuration first" : undefined}
          >
            {toggling ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : enabled ? (
              <ToggleRight className="size-4" />
            ) : (
              <ToggleLeft className="size-4" />
            )}
            {toggling
              ? "Preparing tools… stay on this page"
              : enabled
                ? "Integrations enabled"
                : "Integrations disabled"}
          </button>
        </div>

        <div className="space-y-3 px-5 py-4">
          <div className="flex items-center justify-between">
            <label htmlFor="mcp-config" className="text-sm font-medium">
              Configuration
              <span className="ml-2 text-xs font-normal text-zinc-400">
                Claude-style · one config per account · HTTP/SSE servers only
              </span>
            </label>
            <button
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(SAMPLE_CONFIG);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                } catch {}
              }}
              className="flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-xs text-zinc-500 transition-colors hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-zinc-800 dark:hover:text-zinc-200/70"
            >
              {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
              {copied ? "Copied" : "Insert sample"}
            </button>
          </div>
          <textarea
            id="mcp-config"
            value={text}
            onChange={(e) => setText(e.target.value)}
            spellCheck={false}
            rows={12}
            placeholder={SAMPLE_CONFIG}
            className="w-full resize-y rounded-xl border border-zinc-200 bg-zinc-50/50 p-3.5 font-mono text-xs leading-relaxed outline-none transition-colors focus:border-zinc-400 dark:border-zinc-700 dark:bg-zinc-950/40 dark:focus:border-zinc-500 dark:bg-zinc-800/50"
          />
          {(clientError || error) && (
            <p className="rounded-lg bg-red-50 px-3 py-2 font-mono text-xs text-red-700 dark:bg-red-950/40 dark:text-red-300">
              {clientError ?? error}
            </p>
          )}
          <div className="flex items-center justify-between gap-3 pt-1">
            <p className="text-[11px] text-zinc-400">
              Saving replaces your previous configuration. Use the toggle to turn MCP
              tool access on or off account-wide without deleting the config.
            </p>
            <div className="flex shrink-0 gap-2">
              <Button variant="outline" onClick={load} disabled={saving || loading} className="cursor-pointer">
                Reset
              </Button>
              <Button onClick={save} disabled={saving || loading || !!clientError} className="cursor-pointer disabled:cursor-not-allowed">
                {saving && <Loader2 className="size-4 animate-spin" />}
                {saving ? "Saving…" : "Save configuration"}
              </Button>
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
