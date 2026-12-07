"use client";

import { useEffect, useState, type ReactNode } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { Loader2, MessageSquare, Plus, Globe, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogClose,
} from "@/components/ui/dialog";
import { useAuthState } from "@/lib/auth";
import { apiFetch } from "@/lib/api";
import { createConversation, deleteConversation, listConversations, type ConversationDTO } from "@/lib/chat";
import { useToastHelpers } from "@/components/ui/toast";

interface WorkspaceRow {
  id: string;
  name: string;
}

export default function ChatPage() {
  const router = useRouter();
  const { user, ready } = useAuthState();
  const [conversations, setConversations] = useState<ConversationDTO[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [newOpen, setNewOpen] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<ConversationDTO | null>(null);

  const handleDeleted = (id: string) => {
    setConversations((prev) => (prev ? prev.filter((c) => c.id !== id) : prev));
    setDeleteTarget(null);
  };

  useEffect(() => {
    if (!ready) return; // wait for localStorage hydration before guarding
    if (!user) {
      router.replace("/login");
      return;
    }
    if (user.role === "super_admin" || !user.organizationId) {
      // Chat is scoped to an organization; super admins have no org.
      router.replace("/");
      return;
    }
    listConversations()
      .then((res) => setConversations(res.conversations))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load conversations"))
      .finally(() => setLoading(false));
  }, [user, ready, router]);

  if (!ready || loading || conversations === null) {
    return (
      <main className="flex flex-1 items-center justify-center">
        <Loader2 className="size-6 animate-spin text-zinc-400" />
      </main>
    );
  }

  return (
    <main className="mx-auto w-full max-w-3xl flex-1 animate-in fade-in duration-300 px-4 py-8">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
            Conversations
          </h1>
          <p className="text-sm text-zinc-500">
            Dox answers questions about your organization&apos;s documents.
          </p>
        </div>
        <Button onClick={() => setNewOpen(true)} className="cursor-pointer">
          <Plus className="size-4" />
          New chat
        </Button>
      </div>

      {error && (
        <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">
          {error}
        </p>
      )}

      {conversations.length === 0 ? (
        <div className="mt-16 flex flex-col items-center gap-3 text-center">
          <MessageSquare className="size-10 text-zinc-300 dark:text-zinc-700" />
          <p className="text-sm text-zinc-500">
            No conversations yet. Start one and ask anything about your documents.
          </p>
        </div>
      ) : (
        <ul className="space-y-2">
          {conversations.map((c) => (
            <li key={c.id} className="relative">
              <Link
                href={`/chat/${c.id}`}
                className="flex items-center justify-between gap-3 rounded-xl border border-zinc-200/80 bg-white px-4 py-3 pr-12 transition-colors animate-in rise-in-sm duration-300 ease-out-soft hover:border-zinc-300 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:border-zinc-700/60 dark:bg-zinc-800 dark:border-zinc-700 dark:hover:bg-zinc-800/50 dark:hover:border-zinc-600"
              >
                <span className="min-w-0">
                  <span className="block truncate text-sm font-medium text-zinc-950 dark:text-zinc-50">
                    {c.title}
                  </span>
                  <span className="block text-xs text-zinc-500">
                    {new Date(c.created_at).toLocaleString()}
                  </span>
                </span>
                {c.workspace_id ? (
                  <Badge>workspace</Badge>
                ) : (
                  <Badge className="gap-1">
                    <Globe className="size-3" /> global
                  </Badge>
                )}
              </Link>
              <button
                type="button"
                aria-label={`Delete conversation ${c.title}`}
                onClick={() => setDeleteTarget(c)}
                className="absolute right-3 top-1/2 -translate-y-1/2 flex size-8 cursor-pointer items-center justify-center rounded-lg text-zinc-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40 dark:hover:text-red-400"
              >
                <Trash2 className="size-4" />
              </button>
            </li>
          ))}
        </ul>
      )}

      <NewConversationModal key={newOpen ? "new-open" : "new-closed"} open={newOpen} onOpenChange={setNewOpen} />
      <DeleteConversationModal
        key={deleteTarget ? `delete-${deleteTarget.id}` : "delete-closed"}
        conversation={deleteTarget}
        onClose={() => setDeleteTarget(null)}
        onDeleted={handleDeleted}
      />
    </main>
  );
}

function Badge({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 rounded-full border border-zinc-200 bg-zinc-100 px-2 py-0.5 text-[10px] font-medium text-zinc-600 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300 ${className}`}
    >
      {children}
    </span>
  );
}

function NewConversationModal({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (v: boolean) => void;
}) {
  const router = useRouter();
  const { success, error: toastError } = useToastHelpers();
  const [title, setTitle] = useState("");
  const [scope, setScope] = useState<"global" | "workspace">("global");
  const [workspaces, setWorkspaces] = useState<WorkspaceRow[]>([]);
  const [workspaceId, setWorkspaceId] = useState<string>("");
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // Fetch workspaces for the scope selector. State resets are handled by
    // remounting this modal via `key` when it opens.
    apiFetch<{ workspaces: WorkspaceRow[] }>("/workspace/list?page=1&pageSize=100")
      .then((res) => setWorkspaces(res.workspaces))
      .catch(() => setWorkspaces([]));
  }, []);

  const handleCreate = async () => {
    setCreating(true);
    setError(null);
    try {
      const res = await createConversation(
        scope === "workspace" && workspaceId ? workspaceId : null,
        title.trim() || "New conversation",
      );
      onOpenChange(false);
      success("Conversation created", "");
      router.push(`/chat/${res.conversation.id}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to create conversation";
      setError(msg);
      toastError("Failed", msg);
    } finally {
      setCreating(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogHeader>
        <DialogTitle>New conversation</DialogTitle>
        <DialogDescription>
          The scope decides which documents are searchable: global documents
          only, or that workspace&apos;s documents plus global ones.
        </DialogDescription>
      </DialogHeader>
      <DialogClose onClose={() => onOpenChange(false)} />
      <div className="space-y-4">
        <div className="space-y-1.5">
          <Label htmlFor="convo-title">Title (optional)</Label>
          <Input
            id="convo-title"
            placeholder="e.g. Invoice questions"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            maxLength={300}
          />
        </div>
        <div className="space-y-1.5">
          <Label>Document scope</Label>
          <div className="grid grid-cols-2 gap-2">
            <ScopeOption
              selected={scope === "global"}
              onClick={() => setScope("global")}
              icon={<Globe className="size-4" />}
              label="Global"
              hint="Organization-wide documents"
            />
            <ScopeOption
              selected={scope === "workspace"}
              onClick={() => setScope("workspace")}
              icon={<Plus className="size-4" />}
              label="Workspace"
              hint="Pick a workspace"
            />
          </div>
        </div>
        {scope === "workspace" && (
          <div className="space-y-1.5">
            <Label htmlFor="convo-scope">Workspace</Label>
            <select
              id="convo-scope"
              value={workspaceId}
              onChange={(e) => setWorkspaceId(e.target.value)}
              className="flex h-10 w-full rounded-lg border border-zinc-200 bg-white px-3 py-2 text-sm text-zinc-950 shadow-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950/15 dark:border-zinc-800 dark:bg-zinc-800/60 dark:text-zinc-50 dark:border-zinc-700"
            >
              <option value="">Select a workspace…</option>
              {workspaces.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.name}
                </option>
              ))}
            </select>
            {scope === "workspace" && !workspaceId && (
              <p className="text-xs text-zinc-400">Select a workspace to continue.</p>
            )}
          </div>
        )}
        {error && (
          <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">
            {error}
          </p>
        )}
        <div className="flex justify-end gap-2 pt-1">
          <Button variant="outline" onClick={() => onOpenChange(false)} className="cursor-pointer">
            Cancel
          </Button>
          <Button
            onClick={handleCreate}
            disabled={creating || (scope === "workspace" && !workspaceId)}
            className="cursor-pointer disabled:cursor-not-allowed"
          >
            {creating && <Loader2 className="size-4 animate-spin" />}
            {creating ? "Creating…" : "Create"}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

function DeleteConversationModal({
  conversation,
  onClose,
  onDeleted,
}: {
  conversation: ConversationDTO | null;
  onClose: () => void;
  onDeleted: (id: string) => void;
}) {
  const { success, error: toastError } = useToastHelpers();
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleDelete = async () => {
    if (!conversation) return;
    setDeleting(true);
    setError(null);
    try {
      const res = await deleteConversation(conversation.id);
      success("Conversation deleted", res.message);
      onDeleted(conversation.id);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to delete conversation";
      setError(msg);
      toastError("Failed", msg);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <Dialog open={conversation !== null} onOpenChange={(v) => !v && onClose()}>
      <DialogHeader>
        <DialogTitle>Delete conversation</DialogTitle>
        <DialogDescription>
          {conversation
            ? `This permanently deletes "${conversation.title}" and its entire message history. This cannot be undone.`
            : ""}
        </DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      {error && (
        <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">
          {error}
        </p>
      )}
      <div className="flex justify-end gap-2 pt-1">
        <Button variant="outline" onClick={onClose} className="cursor-pointer">
          Cancel
        </Button>
        <Button
          variant="destructive"
          onClick={handleDelete}
          disabled={deleting}
          className="cursor-pointer disabled:cursor-not-allowed"
        >
          {deleting && <Loader2 className="size-4 animate-spin" />}
          {deleting ? "Deleting…" : "Delete"}
        </Button>
      </div>
    </Dialog>
  );
}

function ScopeOption({
  selected,
  onClick,
  icon,
  label,
  hint,
}: {
  selected: boolean;
  onClick: () => void;
  icon: ReactNode;
  label: string;
  hint: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex cursor-pointer flex-col items-start gap-1 rounded-xl border p-3 text-left transition-colors ${
        selected
          ? "border-zinc-950 bg-zinc-50 dark:border-zinc-100/60 dark:bg-zinc-800/50"
          : "border-zinc-200 hover:bg-zinc-50 dark:border-zinc-800/40/50 dark:border-zinc-700 dark:hover:bg-zinc-800/50"
      }`}
    >
      <span className="flex items-center gap-2 text-sm font-medium text-zinc-950 dark:text-zinc-50">
        {icon}
        {label}
      </span>
      <span className="text-xs text-zinc-500">{hint}</span>
    </button>
  );
}
