"use client";

import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Loader2, Plug, ToggleLeft, ToggleRight, Copy, Check,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { useAuthState } from "@/lib/auth";
import { apiFetch } from "@/lib/api";
import { useToastHelpers } from "@/components/ui/toast";
import { AiCreditsCard } from "@/components/stats/ai-credits-card";

interface McpSettings {
  config: string | Record<string, unknown> | null;
  enabled: boolean;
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
      return `Server "${name}" uses a stdio transport (command/args). DocIQ supports remote HTTP/SSE servers only — use "url" instead.`;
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
      success("MCP configuration saved", res.config ? "Servers will be available in your conversations." : undefined);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save MCP config");
    } finally {
      setSaving(false);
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
      success(res.enabled ? "MCP usage enabled" : "MCP usage disabled");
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
      <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">
        Personal integrations for your account.
      </p>

      <AiCreditsCard />

      <section className="mt-8 overflow-hidden rounded-2xl border border-zinc-200/70 bg-white shadow-sm dark:border-zinc-800/70 dark:bg-zinc-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 px-5 py-4 dark:border-zinc-800/70">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold">
              <Plug className="size-4 text-zinc-400" />
              MCP servers
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
              Connect remote MCP (Model Context Protocol) servers. Their tools become
              available to DocuMate in all your conversations, across every workspace.
            </p>
          </div>
          <button
            onClick={() => toggle(!enabled)}
            disabled={toggling || !hasConfig}
            aria-pressed={enabled}
            className={`flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed ${
              enabled
                ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900/60 dark:bg-emerald-950/40 dark:text-emerald-400"
                : "border-zinc-200 bg-zinc-50 text-zinc-500 hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-800/60 dark:text-zinc-400 dark:hover:bg-zinc-800"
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
            {enabled ? "MCP enabled" : "MCP disabled"}
          </button>
        </div>

        <div className="space-y-3 px-5 py-4">
          <div className="flex items-center justify-between">
            <label htmlFor="mcp-config" className="text-sm font-medium">
              Configuration
              <span className="ml-2 text-xs font-normal text-zinc-400 dark:text-zinc-500">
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
              className="flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-xs text-zinc-500 transition-colors hover:bg-zinc-100 hover:text-zinc-700 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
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
            className="w-full resize-y rounded-xl border border-zinc-200 bg-zinc-50/50 p-3.5 font-mono text-xs leading-relaxed outline-none transition-colors focus:border-zinc-400 dark:border-zinc-700 dark:bg-zinc-950/40 dark:focus:border-zinc-500"
          />
          {(clientError || error) && (
            <p className="rounded-lg bg-red-50 px-3 py-2 font-mono text-xs text-red-700 dark:bg-red-950/40 dark:text-red-300">
              {clientError ?? error}
            </p>
          )}
          <div className="flex items-center justify-between gap-3 pt-1">
            <p className="text-[11px] text-zinc-400 dark:text-zinc-500">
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
