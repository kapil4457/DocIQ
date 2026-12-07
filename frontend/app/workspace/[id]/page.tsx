"use client";

import { use, Suspense, useState, useRef, useEffect, useCallback } from "react";
import { createPortal } from "react-dom";
import { uploadDocument, createUploadKeyTracker, mediaTypeFor } from "@/lib/upload";
import { useToastHelpers } from "@/components/ui/toast";
import {
  ArrowLeft,
  Loader2,
  FileText,
  MoreVertical,
  Upload,
  Users,
  Pencil,
  Trash2,
  X,
  UserPlus,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Check,
  Download,
  ShieldAlert,
  Info,
  MessageSquare,
  Plus,
} from "lucide-react";

const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50 MB
import { useRouter } from "next/navigation";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Dialog, DialogHeader, DialogTitle, DialogDescription, DialogClose } from "@/components/ui/dialog";
import { useAuth } from "@/lib/auth";
import { apiFetch } from "@/lib/api";
import { createConversation, deleteConversation, listConversations, type ConversationDTO } from "@/lib/chat";
import { ReviewActionsPanel } from "@/components/documents/review-actions-panel";

interface WorkspaceDetail {
  id: string;
  name: string;
  creatorId: string;
  memberCount: number;
}

interface MemberRow {
  id: string;
  name: string;
  email: string;
  role: string;
  isCreator: boolean;
}

export default function WorkspacePage({ params }: PageProps<"/workspace/[id]">) {
  return (
    <Suspense
      fallback={
        <div className="flex flex-1 items-center justify-center">
          <Loader2 className="size-6 animate-spin text-zinc-400" />
        </div>
      }
    >
      <WorkspaceInner params={params} />
    </Suspense>
  );
}

function WorkspaceInner({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const router = useRouter();
  const user = useAuth();
  const [workspace, setWorkspace] = useState<WorkspaceDetail | null>(null);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);
  const [conversations, setConversations] = useState<ConversationDTO[] | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ConversationDTO | null>(null);
  const [creatingConversation, setCreatingConversation] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuPos, setMenuPos] = useState<{ top: number; left: number } | null>(null);
  const menuBtnRef = useRef<HTMLButtonElement>(null);
  const [renameOpen, setRenameOpen] = useState(false);
  const [shareOpen, setShareOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);
  const [docCount, setDocCount] = useState<number | null>(null);

  const isCreator = workspace?.creatorId === user?.userId;
  const canManage = isCreator || user?.role === "org_super_admin";

  const loadWorkspace = useCallback(async () => {
    if (id === "new") {
      const name = new URLSearchParams(window.location.search).get("name");
      setWorkspace({ id: "new", name: name ?? "New workspace", creatorId: user?.userId ?? "", memberCount: 1 });
      return;
    }
    try {
      const detail = await apiFetch<WorkspaceDetail>(`/workspace/${id}`);
      setWorkspace(detail);
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : "Failed to load workspace");
    }
  }, [id, user?.userId]);

  useEffect(() => {
    loadWorkspace();
  }, [loadWorkspace]);

  // Conversations linked to THIS workspace (the current user's threads only —
  // conversations are user-owned). The standalone /chat page is the hub for
  // global-scope and cross-scope browsing.
  const loadConversations = useCallback(() => {
    if (id === "new") return;
    listConversations(id)
      .then((res) => setConversations(res.conversations))
      .catch(() => setConversations([]));
  }, [id]);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  // Document count is visible from the start — fetched independently of the
  // Documents panel (which only loads its full list once opened).
  useEffect(() => {
    if (id === "new") return;
    apiFetch<{ total: number }>(`/document/list?workspaceId=${id}&page=1&pageSize=1`)
      .then((res) => setDocCount(res.total))
      .catch(() => setDocCount(null));
  }, [id, workspace?.id]);

  const startConversation = async () => {
    if (creatingConversation) return;
    setCreatingConversation(true);
    try {
      const res = await createConversation(id, "New conversation");
      router.push(`/chat/${res.conversation.id}`);
    } catch (err) {
      console.error(err);
    } finally {
      setCreatingConversation(false);
    }
  };

  const openMenu = () => {
    if (menuOpen) {
      setMenuOpen(false);
      return;
    }
    const btn = menuBtnRef.current;
    if (btn) {
      const rect = btn.getBoundingClientRect();
      setMenuPos({ top: rect.bottom + 4, left: rect.right - 224 });
    }
    setMenuOpen(true);
  };

  if (workspaceError) {
    return (
      <main className="flex flex-1 flex-col items-center justify-center gap-3 px-4 text-center">
        <FileText className="size-10 text-zinc-300 dark:text-zinc-600" />
        <p className="text-sm text-zinc-500">{workspaceError}</p>
        <Button variant="outline" size="sm" onClick={() => router.push("/workspaces")}>
          Back to workspaces
        </Button>
      </main>
    );
  }

  if (!workspace) {
    return (
      <main className="flex flex-1 items-center justify-center">
        <Loader2 className="size-6 animate-spin text-zinc-400" />
      </main>
    );
  }

  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 animate-in fade-in duration-300 flex-col px-4 pb-0 self-stretch">
      <div className="flex flex-wrap items-center gap-3 border-b border-zinc-200/70 py-3 dark:border-zinc-800/70 dark:border-zinc-700">
        <Button variant="ghost" size="icon" onClick={() => router.push("/workspaces")} aria-label="Back to workspaces">
          <ArrowLeft className="size-4" />
        </Button>
        <div className="min-w-0 flex-1">
          <h1 className="truncate text-sm font-semibold">{workspace.name}</h1>
          <p className="text-xs text-zinc-400">
            {workspace.memberCount} {workspace.memberCount === 1 ? "member" : "members"}
          </p>
        </div>
        <Button variant="ghost" size="sm" onClick={() => setDocsOpen(true)}>
          <FileText className="size-4" />
          Documents{docCount !== null ? ` (${docCount})` : ""}
        </Button>
        <Button variant="ghost" size="sm" onClick={() => setUploadOpen(true)}>
          <Upload className="size-4" />
          Upload
        </Button>
        <div className="relative">
          <Button ref={menuBtnRef} variant="ghost" size="icon" onClick={openMenu} aria-label="Workspace options" aria-expanded={menuOpen}>
            <MoreVertical className="size-4" />
          </Button>
        </div>
        {menuOpen && menuPos && (
          <WorkspaceMenu
            pos={menuPos}
            canManage={canManage}
            onClose={() => setMenuOpen(false)}
            onShare={() => setShareOpen(true)}
            onRename={() => setRenameOpen(true)}
            onDelete={() => setDeleteOpen(true)}
          />
        )}
      </div>

      <div className="flex-1 overflow-y-auto py-6">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-zinc-950 dark:text-zinc-50">
            Conversations
          </h2>
          <Button
            size="sm"
            onClick={startConversation}
            disabled={creatingConversation}
            className="cursor-pointer disabled:cursor-not-allowed"
          >
            {creatingConversation ? <Loader2 className="size-4 animate-spin" /> : <Plus className="size-4" />}
            New conversation
          </Button>
        </div>

        {conversations === null ? (
          <div className="flex justify-center py-10">
            <Loader2 className="size-5 animate-spin text-zinc-400" />
          </div>
        ) : conversations.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center py-10 text-center">
            <span className="flex size-12 items-center justify-center rounded-2xl bg-zinc-950/5 dark:bg-white/10">
              <MessageSquare className="size-6 text-zinc-500" />
            </span>
            <h3 className="mt-4 text-base font-semibold">No conversations yet</h3>
            <p className="mt-1.5 max-w-sm text-sm text-zinc-500">
              Start one and Dox will answer questions about this
              workspace&apos;s documents — with citations from the latest
              available versions.
            </p>
          </div>
        ) : (
          <ul className="space-y-2">
            {conversations.map((c) => (
              <li key={c.id}>
                <Link
                  href={`/chat/${c.id}`}
                  className="flex items-center justify-between gap-3 rounded-xl border border-zinc-200/80 bg-white px-4 py-3 transition-colors hover:border-zinc-300 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:border-zinc-700/60 dark:bg-zinc-800 dark:border-zinc-700 dark:hover:bg-zinc-800/50 dark:hover:border-zinc-600"
                >
                  <span className="flex min-w-0 items-center gap-2.5">
                    <MessageSquare className="size-4 shrink-0 text-zinc-400" />
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-medium text-zinc-950 dark:text-zinc-50">
                        {c.title}
                      </span>
                      <span className="block text-xs text-zinc-500">
                        {new Date(c.created_at).toLocaleString()}
                      </span>
                    </span>
                  </span>
                  <span className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      aria-label={`Delete conversation ${c.title}`}
                      onClick={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        setDeleteTarget(c);
                      }}
                      className="flex size-8 cursor-pointer items-center justify-center rounded-lg text-zinc-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40 dark:hover:text-red-400"
                    >
                      <Trash2 className="size-4" />
                    </button>
                    <ChevronRight className="size-4 shrink-0 text-zinc-400" />
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </div>

      <RenameDialog
        open={renameOpen}
        workspace={workspace}
        onClose={() => setRenameOpen(false)}
        onRenamed={(name) => setWorkspace({ ...workspace, name })}
      />
      <DeleteConversationModal
        key={deleteTarget ? `delete-${deleteTarget.id}` : "delete-closed"}
        conversation={deleteTarget}
        onClose={() => setDeleteTarget(null)}
        onDeleted={(id) => {
          setConversations((prev) => (prev ? prev.filter((c) => c.id !== id) : prev));
          setDeleteTarget(null);
        }}
      />
      <ShareDialog open={shareOpen} workspaceId={workspace.id} canManage={canManage} onClose={() => setShareOpen(false)} />
      <DeleteDialog open={deleteOpen} workspaceId={workspace.id} name={workspace.name} onClose={() => setDeleteOpen(false)} />
      <UploadDialog
        open={uploadOpen}
        workspaceId={workspace.id}
        workspaceName={workspace.name}
        onClose={() => setUploadOpen(false)}
        onUploaded={() => loadWorkspace()}
      />
      <DocumentsPanel
        open={docsOpen}
        workspaceId={workspace.id}
        currentUserId={user?.userId}
        privileged={isCreator || user?.role === "org_admin"}
        onClose={() => setDocsOpen(false)}
        onChanged={() => loadWorkspace()}
        onCountChange={setDocCount}
      />
    </main>
  );
}

function WorkspaceMenu({
  pos,
  canManage,
  onClose,
  onShare,
  onRename,
  onDelete,
}: {
  pos: { top: number; left: number };
  canManage: boolean;
  onClose: () => void;
  onShare: () => void;
  onRename: () => void;
  onDelete: () => void;
}) {
  if (typeof document === "undefined") return null;
  return createPortal(
    <>
      <div className="fixed inset-0 z-40" onClick={onClose} />
      <div
        className="fixed z-50 w-48 rounded-xl border border-zinc-200/80 bg-white p-1.5 shadow-xl dark:border-zinc-700 dark:bg-zinc-800 origin-top-right animate-in drop-in duration-200 ease-out-soft"
        style={{ top: pos.top, left: pos.left }}
      >
        <button
          onClick={() => {
            onClose();
            onShare();
          }}
          className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors cursor-pointer/70"
        >
          <Users className="size-4 text-zinc-400" />
          Members
        </button>
        {canManage && (
          <>
            <button
              onClick={() => {
                onClose();
                onRename();
              }}
              className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors cursor-pointer/70"
            >
              <Pencil className="size-4 text-zinc-400" />
              Rename
            </button>
            <button
              onClick={() => {
                onClose();
                onDelete();
              }}
              className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm text-red-600 hover:bg-red-50 dark:text-red-400 dark:hover:bg-red-950/40 transition-colors cursor-pointer"
            >
              <Trash2 className="size-4" />
              Delete workspace
            </button>
          </>
        )}
      </div>
    </>,
    document.body
  );
}

function RenameDialog({
  open,
  workspace,
  onClose,
  onRenamed,
}: {
  open: boolean;
  workspace: WorkspaceDetail;
  onClose: () => void;
  onRenamed: (name: string) => void;
}) {
  const [name, setName] = useState(workspace.name ?? "");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (open) {
      setName(workspace.name ?? "");
      setError(null);
    }
  }, [open, workspace.name]);

  const submit = async () => {
    setSaving(true);
    setError(null);
    try {
      await apiFetch(`/workspace/${workspace.id}`, {
        method: "PATCH",
        body: JSON.stringify({ name }),
      });
      onRenamed(name);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename workspace");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle>Rename workspace</DialogTitle>
        <DialogDescription>Pick a name that tells people what this thread is for.</DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        <div className="space-y-1.5">
          <Label htmlFor="ws-rename">Workspace name</Label>
          <Input id="ws-rename" value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        {error && <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>}
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button onClick={submit} disabled={!name.trim() || saving}>
            {saving && <Loader2 className="size-4 animate-spin" />}
            Save
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

function ShareDialog({
  open,
  workspaceId,
  canManage,
  onClose,
}: {
  open: boolean;
  workspaceId: string;
  canManage: boolean;
  onClose: () => void;
}) {
  const [members, setMembers] = useState<MemberRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [email, setEmail] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    apiFetch<{ members: MemberRow[] }>(`/workspace/${workspaceId}/members`)
      .then((res) => setMembers(res.members))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load members"))
      .finally(() => setLoading(false));
  }, [open, workspaceId]);

  const addMember = async () => {
    setAdding(true);
    setError(null);
    try {
      await apiFetch(`/workspace/${workspaceId}/members`, {
        method: "POST",
        body: JSON.stringify({ email }),
      });
      setEmail("");
      const res = await apiFetch<{ members: MemberRow[] }>(`/workspace/${workspaceId}/members`);
      setMembers(res.members);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add member");
    } finally {
      setAdding(false);
    }
  };

  const removeMember = async (memberId: string) => {
    try {
      await apiFetch(`/workspace/${workspaceId}/members/${memberId}`, { method: "DELETE" });
      setMembers((m) => m.filter((x) => x.id !== memberId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove member");
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle>Workspace members</DialogTitle>
        <DialogDescription>
          {canManage
            ? "Share this workspace with people in your organization."
            : "People who have access to this workspace."}
        </DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        {canManage && (
          <div className="flex gap-2">
            <Input
              type="email"
              placeholder="teammate@company.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
            <Button onClick={addMember} disabled={!email.trim() || adding}>
              {adding ? <Loader2 className="size-4 animate-spin" /> : <UserPlus className="size-4" />}
              Add
            </Button>
          </div>
        )}
        {error && <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>}
        {loading ? (
          <div className="flex justify-center py-8">
            <Loader2 className="size-5 animate-spin text-zinc-400" />
          </div>
        ) : (
          <ul className="max-h-64 space-y-1 overflow-y-auto">
            {members.map((m) => (
              <li key={m.id} className="flex items-center gap-3 rounded-xl px-3 py-2 hover:bg-zinc-50/50 transition-colors/50 dark:hover:bg-zinc-800/50">
                <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-zinc-950/5 text-[11px] font-semibold text-zinc-600 dark:bg-white/10 dark:text-zinc-400">
                  {m.name.split(" ").map((p) => p[0]).slice(0, 2).join("").toUpperCase()}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">{m.name}</span>
                  <span className="block truncate text-xs text-zinc-500">{m.email}</span>
                </span>
                {m.isCreator ? (
                  <Badge>creator</Badge>
                ) : (
                  canManage && (
                    <Button
                      variant="ghost"
                      size="icon"
                      className="size-8 text-zinc-400 hover:text-red-600 dark:hover:text-red-400"
                      aria-label={`Remove ${m.name}`}
                      onClick={() => removeMember(m.id)}
                    >
                      <X className="size-4" />
                    </Button>
                  )
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </Dialog>
  );
}

function DeleteDialog({
  open,
  workspaceId,
  name,
  onClose,
}: {
  open: boolean;
  workspaceId: string;
  name: string;
  onClose: () => void;
}) {
  const router = useRouter();
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const remove = async () => {
    setDeleting(true);
    setError(null);
    try {
      await apiFetch(`/workspace/${workspaceId}`, { method: "DELETE" });
      router.push("/workspaces");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete workspace");
    } finally {
      setDeleting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle>Delete workspace</DialogTitle>
        <DialogDescription>
          Delete "{name}" permanently? Messages in it will be lost. Members keep their accounts.
        </DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        {error && <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>}
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button variant="destructive" onClick={remove} disabled={deleting}>
            {deleting && <Loader2 className="size-4 animate-spin" />}
            {deleting ? "Deleting…" : "Delete workspace"}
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
    <Dialog open={conversation !== null} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle>Delete conversation</DialogTitle>
        <DialogDescription>
          {conversation
            ? `This permanently deletes "${conversation.title}" and its entire message history. This cannot be undone.`
            : ""}
        </DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        {error && <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>}
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button variant="destructive" onClick={handleDelete} disabled={deleting}>
            {deleting && <Loader2 className="size-4 animate-spin" />}
            {deleting ? "Deleting…" : "Delete conversation"}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

function UploadDialog({
  open,
  workspaceId,
  workspaceName,
  onClose,
  onUploaded,
}: {
  open: boolean;
  workspaceId: string;
  workspaceName: string;
  onClose: () => void;
  onUploaded: () => void;
}) {
  const [items, setItems] = useState<{ file: File; name: string; versionOf: string }[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [existingDocs, setExistingDocs] = useState<{ documentId: string; name: string; mediaTypes: string[] }[]>([]);
  const keyTracker = useRef(createUploadKeyTracker());
  const { success, error: toastError } = useToastHelpers();

  useEffect(() => {
    if (!open) return;
    setItems([]);
    setError(null);
    keyTracker.current.reset();
    apiFetch<{ documents: { documentId: string; name: string; mediaTypes: string[] }[] }>(
      `/document/list?workspaceId=${workspaceId}&pageSize=100`
    )
      .then((res) => setExistingDocs(res.documents))
      .catch(() => setExistingDocs([]));
  }, [open, workspaceId]);

  const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50 MB

  // Row edits: name directly; version-target change resets any OTHER row
  // pointing at the same document (no duplicate version targets in a batch).
  const patchItem = (index: number, patch: Partial<{ name: string; versionOf: string }>) => {
    setItems((prev) => prev.map((item, i) => (i === index ? { ...item, ...patch } : item)));
  };

  const setVersionTarget = (index: number, docId: string) => {
    setItems((prev) =>
      prev.map((item, i) => {
        if (i === index) return { ...item, versionOf: docId };
        return item.versionOf === docId ? { ...item, versionOf: "new" } : item;
      })
    );
  };

  const startUpload = async () => {
    if (items.length === 0) return;
    const oversized = items.filter((it) => it.file.size > MAX_FILE_SIZE);
    if (oversized.length > 0) {
      const msg = `File size exceeds maximum allowed limit of 50 MB: ${oversized
        .map((it) => it.file.name)
        .join(", ")}`;
      setError(msg);
      toastError("Upload failed", msg);
      return;
    }
    // Final target-conflict check (belt and braces — the UI prevents it).
    const targets = new Map<string, string>();
    for (const it of items) {
      if (it.versionOf !== "new") {
        if (targets.has(it.versionOf)) {
          const msg = "Two files are set as versions of the same document — each file needs a distinct target.";
          setError(msg);
          toastError("Upload failed", msg);
          return;
        }
        targets.set(it.versionOf, it.file.name);
      }
    }
    setUploading(true);
    setError(null);
    const failed: string[] = [];
    let uploadedCount = 0;
    for (const it of items) {
      try {
        await uploadDocument(
          it.file,
          {
            scope: "workspace",
            workspaceId,
            documentId: it.versionOf !== "new" ? it.versionOf : null,
            documentName: it.name,
            mediaType: mediaTypeFor(it.file.name),
            fileSize: it.file.size,
          },
          keyTracker.current.keyFor(it.file),
        );
        uploadedCount += 1;
      } catch (err) {
        failed.push(it.file.name);
      }
    }
    onUploaded();
    onClose();
    setItems([]);
    keyTracker.current.reset();
    if (failed.length === 0) {
      success(
        uploadedCount === 1 ? "Upload complete" : `${uploadedCount} files uploaded`,
        "Documents uploaded successfully",
      );
    } else {
      if (uploadedCount > 0) {
        success("Partially uploaded", `${uploadedCount} of ${items.length} files uploaded`);
      }
      toastError(
        failed.length === 1 ? "Upload failed" : `${failed.length} uploads failed`,
        `Failed: ${failed.join(", ")}`,
      );
    }
    setUploading(false);
  };

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle>Upload to {workspaceName}</DialogTitle>
        <DialogDescription>These documents will only be available inside this workspace.</DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        <label
          className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-4 py-8 text-center transition-colors ${
            items.length > 0
              ? "border-zinc-950/20 bg-zinc-50 dark:border-zinc-100/20/40 dark:bg-zinc-800/50"
              : "border-zinc-200 hover:border-zinc-300 hover:bg-zinc-50 dark:border-zinc-700 dark:hover:border-zinc-600/40/50 dark:hover:bg-zinc-800/50"
          }`}
        >
          <input
            type="file"
            multiple
            className="sr-only"
            accept=".pdf,.docx,.txt,.md,.png,.html,.csv,.xlsx,.pptx"
            onChange={(e) =>
              setItems(
                Array.from(e.target.files ?? []).map((f) => ({
                  file: f,
                  name: f.name,
                  versionOf: "new",
                }))
              )
            }
          />
          <FileText className="size-6 text-zinc-400" />
          {items.length > 0 ? (
            <span className="text-sm font-medium">
              {items.length === 1 ? items[0].file.name : `${items.length} files selected`}
            </span>
          ) : (
            <>
              <span className="text-sm font-medium">Select file(s)</span>
              <span className="text-xs text-zinc-400">PDF, DOCX, XLSX, PPTX, TXT, MD, PNG, HTML or CSV · Max 50 MB each</span>
            </>
          )}
        </label>

        <div className="max-h-[45vh] space-y-2 overflow-y-auto pr-1">
          {items.map((item, index) => {
          // Media-type compatible targets, minus documents claimed by OTHER rows.
          const claimedByOthers = new Set(
            items
              .filter((_, j) => j !== index && items[j].versionOf !== "new")
              .map((it) => it.versionOf)
          );
          return (
            <div
              key={index}
              className="space-y-2.5 rounded-xl border border-zinc-200/80 bg-zinc-50/60 p-3 dark:border-zinc-800/40 dark:bg-zinc-800/50 dark:border-zinc-700"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-2 text-sm font-medium text-zinc-950 dark:text-zinc-50">
                  <FileText className="size-3.5 shrink-0 text-zinc-400" />
                  <span className="truncate">{item.file.name}</span>
                </span>
                <span className="shrink-0 text-[11px] text-zinc-400">
                  {item.file.size > 1024 * 1024
                    ? `${(item.file.size / (1024 * 1024)).toFixed(1)} MB`
                    : `${Math.max(1, Math.round(item.file.size / 1024))} KB`}
                </span>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor={`ws-doc-name-${index}`}>Display name</Label>
                <Input
                  id={`ws-doc-name-${index}`}
                  value={item.name}
                  onChange={(e) => patchItem(index, { name: e.target.value })}
                  placeholder={item.file.name}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor={`ws-doc-version-${index}`}>Add as</Label>
                <select
                  id={`ws-doc-version-${index}`}
                  value={item.versionOf}
                  onChange={(e) => setVersionTarget(index, e.target.value)}
                  className="flex h-10 w-full rounded-lg border border-zinc-200 bg-white px-3 py-2 text-sm text-zinc-950 shadow-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950/15 dark:border-zinc-800 dark:bg-zinc-800/60 dark:text-zinc-50 cursor-pointer dark:border-zinc-700"
                >
                  <option value="new">New document</option>
                  {existingDocs
                    .filter(
                      (d) =>
                        !claimedByOthers.has(d.documentId) &&
                        (d.mediaTypes.length === 0 ||
                          d.mediaTypes.includes(mediaTypeFor(item.file.name)))
                    )
                    .map((d) => (
                      <option key={d.documentId} value={d.documentId}>
                        New version of: {d.name}
                      </option>
                    ))}
                </select>
                {item.versionOf !== "new" && (
                  <p className="text-xs text-zinc-400">
                    Versions must match the document&apos;s type ({mediaTypeFor(item.file.name)}).
                  </p>
                )}
              </div>
            </div>
          );
        })}
        </div>

        {error && (
          <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>
        )}
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose} className="cursor-pointer">Cancel</Button>
          <Button onClick={startUpload} disabled={items.length === 0 || uploading} className="cursor-pointer disabled:cursor-not-allowed">
            {uploading && <Loader2 className="size-4 animate-spin" />}
            {uploading ? "Uploading…" : `Upload${items.length > 1 ? ` (${items.length})` : ""}`}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}

interface DocVersion {
  versionId: string;
  status: "pending" | "uploaded" | "security_pending" | "security_running" | "security_failed" | "processing" | "ingesting" | "processing_failed" | "available" | "aborted" | "quarantined";
  isActive: boolean;
  uploadedByName: string | null;
  uploadedById?: string | null;
  fileSize: number | null;
  createdAt: string;
  quarantineReason?: string | null;
}

function hasErrorDetail(status: DocVersion["status"]) {
  return status === "security_failed" || status === "quarantined" || status === "processing_failed" || status === "aborted";
}

/** Split a stored failure reason into readable, formatted lines. */
function formatFailureReason(reason: string): { title: string; details: string[] } {
  const match = reason.match(/^(.*?)\s*\(failed:\s*([\s\S]+)\)\s*$/);
  if (match) {
    const checks = match[2].split(",").map((c) => c.trim()).filter(Boolean);
    return { title: match[1].trim(), details: checks.map((c) => `Failed check: ${c}`) };
  }
  if (reason.includes("; ")) {
    const [first, ...rest] = reason.split("; ");
    return { title: first.trim(), details: rest.map((r) => r.trim()) };
  }
  return { title: reason.trim(), details: [] };
}

function FailureDetailDialog({
  open,
  versionId,
  status,
  reason,
  onClose,
}: {
  open: boolean;
  versionId: string;
  status: DocVersion["status"];
  reason: string | null | undefined;
  onClose: () => void;
}) {
  const { title, details } = formatFailureReason(reason || "No failure details were recorded for this version.");
  const isInfected = /malware|antivirus/i.test(title);
  const badgeClass =
    status === "available"
      ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300"
      : status === "uploaded" || status === "security_pending"
        ? "bg-sky-100 text-sky-700 dark:bg-sky-900/50 dark:text-sky-300"
        : "bg-red-100 text-red-700 dark:bg-red-900/50 dark:text-red-300";

  return (
    <Dialog open={open} onOpenChange={(o) => !o && onClose()}>
      <DialogHeader>
        <DialogTitle className="flex items-center gap-2">
          <ShieldAlert className="size-5 text-red-600 dark:text-red-400" />
          Security check details
        </DialogTitle>
        <DialogDescription>
          Version {versionId.slice(0, 8)}
        </DialogDescription>
      </DialogHeader>
      <DialogClose onClose={onClose} />
      <div className="space-y-4">
        <div className="rounded-xl border border-red-200 bg-red-50/60 p-4 dark:border-red-900/50 dark:bg-red-950/30">
          <p className="text-[11px] font-medium uppercase tracking-wider text-red-500 dark:text-red-400">
            {isInfected ? "Threat detected" : "Failure reason"}
          </p>
          <p className="mt-1.5 text-sm font-medium text-red-800 dark:text-red-200">{title}</p>
        </div>
        {details.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">Details</p>
            <ul className="space-y-1">
              {details.map((d, i) => (
                <li key={i} className="flex items-start gap-2 rounded-lg bg-zinc-50 px-3 py-2 text-xs text-zinc-700/60 dark:text-zinc-300 dark:bg-zinc-800/50">
                  <span className="mt-1 size-1.5 shrink-0 rounded-full bg-zinc-400" />
                  <span className="font-mono">{d}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        <div className="rounded-lg bg-zinc-50 px-3 py-2.5 text-xs text-zinc-500/40 dark:bg-zinc-800/50">
          This file was not promoted to your knowledge base. Upload a corrected version as a new version of this document.
        </div>
        <div className="flex justify-end">
          <Button variant="outline" onClick={onClose}>Close</Button>
        </div>
      </div>
    </Dialog>
  );
}

interface DocRow {
  documentId: string;
  name: string;
  uploadedByName: string | null;
  createdAt: string;
  versionCount: number;
  versions: DocVersion[];
}

/** Human-readable file size: B / KB / MB / GB with sensible precision. */
function formatFileSize(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb >= 100 ? kb.toFixed(0) : kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb >= 100 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
  return `${(mb / 1024).toFixed(1)} GB`;
}

/**
 * Mirrors the backend download rules:
 *  - AVAILABLE: anyone who can see the document
 *  - Any other stage: workspace creator, org admin (member), or the
 *    uploader of that specific version (uploadedById === currentUserId).
 */
function canDownloadVersion(
  status: DocVersion["status"],
  uploadedById: string | null | undefined,
  currentUserId: string | undefined,
  privileged: boolean
): boolean {
  if (status === "available") return true;
  if (!currentUserId) return false;
  return privileged || uploadedById === currentUserId;
}

function DocumentsPanel({
  open,
  workspaceId,
  currentUserId,
  privileged,
  onClose,
  onChanged,
  onCountChange,
}: {
  open: boolean;
  workspaceId: string;
  currentUserId?: string;
  /** Workspace creator or org admin (member) - may download at any stage. */
  privileged: boolean;
  onClose: () => void;
  onChanged: () => void;
  onCountChange: (count: number) => void;
}) {
  const [docs, setDocs] = useState<DocRow[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [confirmDocId, setConfirmDocId] = useState<string | null>(null);
  const [confirmVersionId, setConfirmVersionId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [downloadingVersionId, setDownloadingVersionId] = useState<string | null>(null);
  const [detailVersion, setDetailVersion] = useState<DocVersion | null>(null);
  const PAGE_SIZE = 8;

  const load = useCallback(async (p: number) => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<PagedDocs>(`/document/list?workspaceId=${workspaceId}&page=${p}&pageSize=${PAGE_SIZE}`);
      setDocs(res.documents);
      setTotal(res.total);
      onCountChange(res.total);
      // Clamp: if the dataset shrank (deletes by us or others) and the
      // requested page no longer exists, fall back to the last valid page.
      const maxPage = Math.max(1, Math.ceil(res.total / PAGE_SIZE));
      if (res.documents.length === 0 && res.total > 0 && p > maxPage) {
        setLoading(false);
        return load(maxPage);
      }
      setPage(res.page);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents");
    } finally {
      setLoading(false);
    }
  }, [workspaceId, onCountChange]);

  useEffect(() => {
    if (open) {
      setPage(1);
      setExpandedId(null);
      setConfirmDocId(null);
      setConfirmVersionId(null);
      load(1);
    }
  }, [open, load]);

  useEffect(() => {
    if (open) load(page);
  }, [page, open, load]);

  if (!open || typeof document === "undefined") return null;

  const deleteDocument = async (documentId: string) => {
    setDeleting(true);
    try {
      await apiFetch(`/document/${documentId}`, { method: "DELETE" });
      setConfirmDocId(null);
      const remainingOnPage = docs.length - 1;
      if (remainingOnPage === 0 && page > 1) setPage(page - 1);
      else await load(page);
      onChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document");
    } finally {
      setDeleting(false);
    }
  };

  const deleteVersion = async (documentId: string, versionId: string) => {
    setDeleting(true);
    try {
      await apiFetch(`/document/${documentId}/versions/${versionId}`, { method: "DELETE" });
      setConfirmVersionId(null);
      await load(page);
      onChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete version");
    } finally {
      setDeleting(false);
    }
  };

  const downloadVersion = async (documentId: string, versionId: string, fallbackName: string) => {
    setDownloadingVersionId(versionId);
    try {
      const res = await apiFetch<{ url: string; filename: string }>(
        `/document/${documentId}/versions/${versionId}/download`
      );
      const anchor = window.document.createElement("a");
      anchor.href = res.url;
      anchor.download = res.filename || fallbackName;
      window.document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start download");
    } finally {
      setDownloadingVersionId(null);
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return createPortal(
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 overflow-y-auto">
      <div className="absolute inset-0 bg-zinc-950/40 backdrop-blur-sm animate-in fade-in duration-200" onClick={onClose} />
      <div className="relative z-10 w-full max-w-3xl rounded-2xl border border-zinc-200/80 bg-white shadow-xl animate-in slide-up-fade duration-300 ease-out-soft dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
        <div className="flex items-center justify-between border-b border-zinc-200/70 px-5 py-4 dark:border-zinc-800/70 dark:border-zinc-700">
          <div>
            <h2 className="text-base font-semibold tracking-tight">Workspace documents</h2>
            <p className="text-xs text-zinc-500">
              {total} {total === 1 ? "document" : "documents"} · click a row to see its version trail
            </p>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close">
            <X className="size-4" />
          </Button>
        </div>

        <div className="max-h-[70vh] overflow-y-auto p-4">
          {loading ? (
            <div className="flex items-center justify-center py-16">
              <Loader2 className="size-6 animate-spin text-zinc-400" />
            </div>
          ) : error ? (
            <p className="py-8 text-center text-sm text-red-600 dark:text-red-400">{error}</p>
          ) : docs.length === 0 ? (
            <div className="flex flex-col items-center gap-2 py-14 text-center">
              <FileText className="size-8 text-zinc-300 dark:text-zinc-600" />
              <p className="text-sm font-medium">No documents yet</p>
              <p className="text-sm text-zinc-500">Use the Upload button to add the first one.</p>
            </div>
          ) : (
            <div className="overflow-x-auto"><table className="w-full text-sm">
              <thead>
                <tr className="border-b border-zinc-200/70 text-left text-xs uppercase tracking-wider text-zinc-400 dark:border-zinc-800/70 dark:border-zinc-700">
                  <th className="px-3 py-2.5 font-medium">Document</th>
                  <th className="px-3 py-2.5 font-medium">Versions</th>
                  <th className="px-3 py-2.5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {docs.map((doc) => (
                  <DocumentRow
                    key={doc.documentId}
                    doc={doc}
                    expanded={expandedId === doc.documentId}
                    onToggle={() => setExpandedId(expandedId === doc.documentId ? null : doc.documentId)}
                    confirmDocDelete={confirmDocId === doc.documentId}
                    onConfirmDocDelete={() => setConfirmDocId(doc.documentId)}
                    onCancelDocDelete={() => setConfirmDocId(null)}
                    onDeleteDoc={() => deleteDocument(doc.documentId)}
                    confirmVersionId={confirmVersionId}
                    onConfirmVersionDelete={(vid) => setConfirmVersionId(vid)}
                    onCancelVersionDelete={() => setConfirmVersionId(null)}
                    onDeleteVersion={(vid) => deleteVersion(doc.documentId, vid)}
                    deleting={deleting}
                    downloadingVersionId={downloadingVersionId}
                    onDownloadVersion={(vid, name) => downloadVersion(doc.documentId, vid, name)}
                    onShowDetail={setDetailVersion}
                    currentUserId={currentUserId}
                    privileged={privileged}
                  />
                ))}
              </tbody>
            </table></div>
          )}
        </div>

        {detailVersion && (
          <FailureDetailDialog
            open
            versionId={detailVersion.versionId}
            status={detailVersion.status}
            reason={detailVersion.quarantineReason}
            onClose={() => setDetailVersion(null)}
          />
        )}

        {total > PAGE_SIZE && (
          <div className="flex items-center justify-between border-t border-zinc-200/70 px-5 py-3 dark:border-zinc-800/70 dark:border-zinc-700">
            <p className="text-sm text-zinc-500">{total} total</p>
            <div className="flex items-center gap-2">
              <Button variant="outline" size="sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>
                <ChevronLeft className="size-4" />
                Prev
              </Button>
              <span className="px-2 text-sm tabular-nums text-zinc-600 dark:text-zinc-400">
                {page} of {totalPages}
              </span>
              <Button variant="outline" size="sm" disabled={page >= totalPages} onClick={() => setPage(page + 1)}>
                Next
                <ChevronRight className="size-4" />
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>,
    document.body
  );
}

interface PagedDocs {
  documents: DocRow[];
  total: number;
  page: number;
  pageSize: number;
}

function DocumentRow({
  doc,
  expanded,
  onToggle,
  confirmDocDelete,
  onConfirmDocDelete,
  onCancelDocDelete,
  onDeleteDoc,
  confirmVersionId,
  onConfirmVersionDelete,
  onCancelVersionDelete,
  onDeleteVersion,
  deleting,
  downloadingVersionId,
  onDownloadVersion,
  onShowDetail,
  currentUserId,
  privileged,
}: {
  doc: DocRow;
  expanded: boolean;
  onToggle: () => void;
  confirmDocDelete: boolean;
  onConfirmDocDelete: () => void;
  onCancelDocDelete: () => void;
  onDeleteDoc: () => void;
  confirmVersionId: string | null;
  onConfirmVersionDelete: (vid: string) => void;
  onCancelVersionDelete: () => void;
  onDeleteVersion: (vid: string) => void;
  deleting: boolean;
  downloadingVersionId: string | null;
  onDownloadVersion: (vid: string, filename: string) => void;
  onShowDetail: (v: DocVersion) => void;
  currentUserId?: string;
  privileged: boolean;
}) {
  return (
    <>
      <tr
        className={`border-b border-zinc-100 cursor-pointer transition-colors hover:bg-zinc-50/70 dark:border-zinc-800/50 dark:hover:bg-zinc-800/30 ${expanded ? "bg-zinc-50/70/30 dark:bg-zinc-800/50" : ""}`}
        onClick={onToggle}
      >
        <td className="px-3 py-3">
          <div className="flex items-center gap-2.5">
            <ChevronDown className={`size-4 text-zinc-400 transition-transform duration-200 ${expanded ? "rotate-180" : ""}`} />
            <FileText className="size-4 shrink-0 text-zinc-400" />
            <div className="min-w-0">
              <p className="truncate font-medium">{doc.name}</p>
              <p className="text-xs text-zinc-500">
                by {doc.uploadedByName ?? "Unknown"} · {new Date(doc.createdAt).toLocaleDateString()}
              </p>
            </div>
          </div>
        </td>
        <td className="px-3 py-3">
          <Badge>
            {doc.versionCount} {doc.versionCount === 1 ? "version" : "versions"}
          </Badge>
        </td>
        <td className="px-3 py-3 text-right" onClick={(e) => e.stopPropagation()}>
          {confirmDocDelete ? (
            <span className="inline-flex items-center gap-1.5">
              <Button variant="destructive" size="sm" onClick={onDeleteDoc} disabled={deleting}>
                {deleting ? <Loader2 className="size-4 animate-spin" /> : <Check className="size-4" />}
                Delete trail
              </Button>
              <Button variant="ghost" size="sm" onClick={onCancelDocDelete}>Cancel</Button>
            </span>
          ) : (
            <Button
              variant="ghost"
              size="icon"
              className="size-8 text-zinc-400 hover:text-red-600 dark:hover:text-red-400 cursor-pointer"
              aria-label={`Delete ${doc.name}`}
              onClick={onConfirmDocDelete}
            >
              <Trash2 className="size-4" />
            </Button>
          )}
        </td>
      </tr>
      {expanded && (
        <tr className="border-b border-zinc-100 dark:border-zinc-800/50">
          <td colSpan={3} className="px-3 pb-4 pt-1">
            <div className="ml-6 max-h-56 overflow-y-auto rounded-xl border border-zinc-200/70 bg-zinc-50/60 p-3 dark:border-zinc-800/30 dark:bg-zinc-800/50 dark:border-zinc-700">
              <p className="mb-2 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
                Version trail · newest first
              </p>
              <ol className="relative space-y-2.5 border-l border-zinc-200 pl-4 dark:border-zinc-700">
                {doc.versions.map((v) => (
                  <li key={v.versionId} className="relative flex flex-wrap items-center gap-2.5 animate-in rise-in-sm duration-300 ease-out-soft">
                    <span
                      className={`absolute -left-[21px] size-2.5 rounded-full border-2 border-zinc-50 dark:border-zinc-900 ${
                        v.status === "available"
                          ? "bg-emerald-500"
                          : v.status === "uploaded"
                            ? "bg-sky-500"
                          : v.status === "security_pending"
                            ? "bg-sky-500"
                          : v.status === "security_running"
                            ? "bg-violet-500"
                          : v.status === "security_failed"
                            ? "bg-red-500"
                          : v.status === "processing" || v.status === "ingesting"
                              ? "bg-violet-500"
                          : v.status === "pending"
                            ? "bg-amber-400"
                          : v.status === "quarantined"
                            ? "bg-red-500"
                            : "bg-zinc-300 dark:bg-zinc-600"
                      }`}
                    />
                    <div className="min-w-0 flex-1">
                      <p className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-mono font-medium text-zinc-700 dark:text-zinc-300">
                          {v.versionId.slice(0, 8)}
                        </span>
                        {v.status === "available" && v.isActive && (
                          <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300">
                            Used for response generation
                          </span>
                        )}
                        <Badge className={(
                          v.status === "available" ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300" :
                          v.status === "uploaded" ? "bg-sky-100 text-sky-700 dark:bg-sky-900/50 dark:text-sky-300" :
                          v.status === "security_pending" ? "bg-sky-100 text-sky-700 dark:bg-sky-900/50 dark:text-sky-300" :
                          v.status === "security_running" ? "bg-violet-100 text-violet-700 dark:bg-violet-900/50 dark:text-violet-300" :
                          v.status === "security_failed" ? "bg-red-100 text-red-700 dark:bg-red-900/50 dark:text-red-300" :
                          v.status === "processing" || v.status === "ingesting" ? "bg-violet-100 text-violet-700 dark:bg-violet-900/50 dark:text-violet-300" :
                          v.status === "pending" ? "bg-amber-100 text-amber-700 dark:bg-amber-900/50 dark:text-amber-300" :
                          v.status === "quarantined" ? "bg-red-100 text-red-700 dark:bg-red-900/50 dark:text-red-300" :
                          "bg-zinc-100 text-zinc-700/50 dark:text-zinc-300 dark:bg-zinc-800/70"
                        )}>
                          {v.status === "available" ? "Ready" :
                           v.status === "uploaded" ? "Uploaded" :
                           v.status === "security_pending" ? "Security Pending" :
                           v.status === "security_running" ? "Security Running" :
                           v.status === "security_failed" ? "Security Failed" :
                           v.status === "processing" ? "Processing" :
                           v.status === "ingesting" ? "Ingesting" :
                           v.status === "pending" ? "Uploading" :
                           v.status === "processing_failed" ? "Processing Failed" :
                           v.status === "quarantined" ? "Quarantined" : "Aborted"}
                        </Badge>
                      </p>
                      <p className="mt-0.5 text-[11px] text-zinc-500">
                        {v.uploadedByName ?? "Unknown"} · {new Date(v.createdAt).toLocaleString()}
                        {v.fileSize !== null && ` · ${formatFileSize(v.fileSize)}`}
                      </p>
                    </div>
                    {(v.status === "available" || canDownloadVersion(v.status, v.uploadedById, currentUserId, privileged)) && (
                      <Button
                        variant="ghost"
                        size="icon"
                        className="size-7 text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200 cursor-pointer"
                        aria-label="Download this version"
                        disabled={downloadingVersionId === v.versionId}
                        onClick={() => onDownloadVersion(v.versionId, doc.name)}
                      >
                        {downloadingVersionId === v.versionId
                          ? <Loader2 className="size-3.5 animate-spin" />
                          : <Download className="size-3.5" />}
                      </Button>
                    )}
                    {hasErrorDetail(v.status) && (
                      <Button
                        variant="ghost"
                        size="icon"
                        className="size-7 text-red-400 hover:text-red-600 dark:hover:text-red-300 cursor-pointer"
                        aria-label="Security check details"
                        onClick={() => onShowDetail(v)}
                      >
                        <Info className="size-3.5" />
                      </Button>
                    )}
                    {confirmVersionId === v.versionId ? (
                      <span className="inline-flex items-center gap-1">
                        <Button variant="destructive" size="sm" onClick={() => onDeleteVersion(v.versionId)} disabled={deleting} className="cursor-pointer disabled:cursor-not-allowed">
                          {deleting ? <Loader2 className="size-4 animate-spin" /> : <Check className="size-4" />}
                          Sure?
                        </Button>
                        <Button variant="ghost" size="sm" onClick={onCancelVersionDelete} className="cursor-pointer">Cancel</Button>
                      </span>
                    ) : (
                      <Button
                        variant="ghost"
                        size="icon"
                        className="size-7 text-zinc-300 hover:text-red-600 dark:text-zinc-600 dark:hover:text-red-400 cursor-pointer"
                        aria-label="Delete this version"
                        onClick={() => onConfirmVersionDelete(v.versionId)}
                      >
                        <Trash2 className="size-3.5" />
                      </Button>
                    )}
                  </li>
                ))}
              </ol>
            </div>

            {privileged && <ReviewActionsPanel documentId={doc.documentId} />}
          </td>
        </tr>
      )}
    </>
  );
}
