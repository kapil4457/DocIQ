"use client";

import { useState, useRef, useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
    Coins, MessageSquare, FolderOpen, LogIn, Upload, LogOut, ChevronDown, FileText, Loader2, Building2, Users, Sparkles, UserRound, Settings } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Dialog, DialogHeader, DialogTitle, DialogDescription, DialogClose } from "@/components/ui/dialog";
import { useAuth, setUser, canUploadDocuments, type AuthUser } from "@/lib/auth";
import { uploadDocument, createUploadKeyTracker, mediaTypeFor } from "@/lib/upload";
import { apiFetch } from "@/lib/api";
import { useToastHelpers } from "@/components/ui/toast";

export function Navbar() {
  const user = useAuth();
  const [accountOpen, setAccountOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);

  return (
    <header className="sticky top-0 z-40 border-b border-zinc-200/60 bg-white/70 backdrop-blur-xl dark:border-zinc-800/60 dark:bg-zinc-950/70">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          <span className="flex size-7 items-center justify-center rounded-lg bg-zinc-950 text-zinc-50 dark:bg-zinc-50 dark:text-zinc-950">
            <MessageSquare className="size-4" />
          </span>
          DocIQ
        </Link>

        <nav className="flex items-center gap-1.5">
          {user && user.role !== "super_admin" && <WorkspacesButton />}
          {user && user.organizationId && (
            <Link href="/chat">
              <Button variant="ghost" size="sm" className="cursor-pointer">
                <Sparkles className="size-4" />
                Chat
              </Button>
            </Link>
          )}
          {canUploadDocuments(user) && <UploadButton open={uploadOpen} onOpenChange={setUploadOpen} />}
          {user?.role === "super_admin" && (
            <Link href="/admin/ai-gateways">
              <Button variant="ghost" size="sm" className="cursor-pointer">
                <Coins className="size-4" />
                AI Gateways
              </Button>
            </Link>
          )}
          {user?.role === "super_admin" && (
            <Link href="/manage-organizations">
              <Button variant="ghost" size="sm" className="cursor-pointer">
                <Building2 className="size-4" />
                Manage Organizations
              </Button>
            </Link>
          )}
          {user?.role === "org_super_admin" && (
            <Link href="/my-organization">
              <Button variant="ghost" size="sm" className="cursor-pointer">
                <Users className="size-4" />
                My Organization
              </Button>
            </Link>
          )}
          {(user?.role === "org_admin" || user?.role === "org_super_admin" || user?.role === "participant") && (
            <Link href="/global-documents">
              <Button variant="ghost" size="sm" className="cursor-pointer">
                <FileText className="size-4" />
                Global Documents
              </Button>
            </Link>
          )}
          {user ? <AccountButton user={user} open={accountOpen} onOpenChange={setAccountOpen} /> : <AuthButtons />}
        </nav>
      </div>
    </header>
  );
}

function AuthButtons() {
  return (
    <div className="flex items-center gap-2">
      <Link href="/login">
        <Button size="sm" className="cursor-pointer">
          <LogIn className="size-4" />
          Log in
        </Button>
      </Link>
    </div>
  );
}

function AccountButton({
  user,
  open,
  onOpenChange,
}: {
  user: AuthUser;
  open: boolean;
  onOpenChange: (v: boolean) => void;
}) {
  const router = useRouter();
  const initials = user.name
    .split(" ")
    .map((p) => p[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  return (
    <div className="relative">
      <Button variant="ghost" size="sm" onClick={() => onOpenChange(!open)} aria-expanded={open} className="cursor-pointer">
        <span className="flex size-6 items-center justify-center rounded-full bg-zinc-950 text-[10px] font-semibold text-zinc-50 dark:bg-zinc-100 dark:text-zinc-950">
          {initials}
        </span>
        <ChevronDown className="size-3.5 text-zinc-400" />
      </Button>
      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => onOpenChange(false)} />
          <div className="absolute right-0 z-50 mt-2 w-60 rounded-xl border border-zinc-200/80 bg-white p-1.5 shadow-lg dark:border-zinc-800 dark:bg-zinc-900 origin-top-right animate-in drop-in duration-200 ease-out-soft">
            <div className="border-b border-zinc-100 px-3 py-2.5 dark:border-zinc-800">
              <p className="truncate text-sm font-medium text-zinc-950 dark:text-zinc-50">{user.name}</p>
              <p className="truncate text-xs text-zinc-500 dark:text-zinc-400">{user.email}</p>
            </div>
            <div className="px-3 py-1.5">
              <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
                {user.role.replace("_", " ")}
              </span>
            </div>
            <button
              onClick={() => {
                onOpenChange(false);
                router.push("/profile");
              }}
              className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-zinc-800 transition-colors cursor-pointer"
            >
              <UserRound className="size-4 text-zinc-400" />
              Profile
            </button>
            <button
              onClick={() => {
                onOpenChange(false);
                router.push("/settings");
              }}
              className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-zinc-700 hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-zinc-800 transition-colors cursor-pointer"
            >
              <Settings className="size-4 text-zinc-400" />
              Settings
            </button>
            <button
              onClick={() => {
                setUser(null);
                onOpenChange(false);
                router.push("/login");
              }}
              className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-red-600 hover:bg-red-50 dark:text-red-400 dark:hover:bg-red-950/40 transition-colors cursor-pointer"
            >
              <LogOut className="size-4" />
              Log out
            </button>
          </div>
        </>
      )}
    </div>
  );
}

function WorkspacesButton() {
  return (
    <Link href="/workspaces">
      <Button variant="ghost" size="sm" className="cursor-pointer">
        <FolderOpen className="size-4" />
        Workspaces
      </Button>
    </Link>
  );
}

function UploadButton({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (v: boolean) => void;
}) {
  const [items, setItems] = useState<{ file: File; name: string; versionOf: string }[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [existingDocs, setExistingDocs] = useState<{ documentId: string; name: string; mediaTypes?: string[] }[]>([]);
  const keyTracker = useRef(createUploadKeyTracker());
  const { success, error: toastError } = useToastHelpers();

  useEffect(() => {
    if (!open) return;
    setItems([]);
    setError(null);
    keyTracker.current.reset();
    apiFetch<{ documents: { documentId: string; name: string; mediaTypes?: string[] }[] }>(
      `/document/global?page=1&pageSize=100`
    )
      .then((res) => setExistingDocs(res.documents))
      .catch(() => setExistingDocs([]));
  }, [open]);

  const MAX_FILE_SIZE = 500 * 1024 * 1024; // 500 MB

  // Row edits: the display name changes directly; a version-target change
  // resets any OTHER row that pointed at the same document — a batch can
  // never contain two files as versions of the same document.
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

  const handleUpload = async () => {
    if (items.length === 0) return;
    const oversized = items.filter((it) => it.file.size > MAX_FILE_SIZE);
    if (oversized.length > 0) {
      const msg = `File size exceeds maximum allowed limit of 500 MB: ${oversized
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
            scope: "global",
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
    onOpenChange(false);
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
    <>
      <Button variant="ghost" size="sm" onClick={() => onOpenChange(true)}>
        <Upload className="size-4" />
        Upload
      </Button>
      <Dialog open={open} onOpenChange={onOpenChange}>
        <DialogHeader>
          <DialogTitle>Upload global document</DialogTitle>
          <DialogDescription>
            Available across every workspace in your organization. Workspace-specific files are uploaded from within a workspace.
          </DialogDescription>
        </DialogHeader>
        <DialogClose onClose={() => onOpenChange(false)} />
        <div className="space-y-4">
          <label
            className={`
              flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-4 py-8 text-center transition-colors
              ${
                items.length > 0
                  ? "border-zinc-950/20 bg-zinc-50 dark:border-zinc-100/20 dark:bg-zinc-800/40"
                  : "border-zinc-200 hover:border-zinc-300 hover:bg-zinc-50 dark:border-zinc-700 dark:hover:border-zinc-600 dark:hover:bg-zinc-800/40"
              }
            `}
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
              <span className="text-sm font-medium text-zinc-950 dark:text-zinc-50">
                {items.length === 1 ? items[0].file.name : `${items.length} files selected`}
              </span>
            ) : (
              <>
                <span className="text-sm font-medium text-zinc-950 dark:text-zinc-50">
                  Select file(s)
                </span>
                <span className="text-xs text-zinc-400">PDF, DOCX, XLSX, PPTX, TXT, MD, PNG, HTML or CSV · Max 500 MB each</span>
              </>
            )}
          </label>

          <div className="max-h-[45vh] space-y-2 overflow-y-auto pr-1">
            {items.map((item, index) => {
            // Documents already claimed as version targets by OTHER rows
            // cannot be selected again.
            const claimedByOthers = new Set(
              items
                .filter((_, j) => j !== index && items[j].versionOf !== "new")
                .map((it) => it.versionOf)
            );
            return (
              <div
                key={index}
                className="space-y-2.5 rounded-xl border border-zinc-200/80 bg-zinc-50/60 p-3 dark:border-zinc-800 dark:bg-zinc-800/40"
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
                  <Label htmlFor={`doc-name-${index}`}>Display name</Label>
                  <Input
                    id={`doc-name-${index}`}
                    value={item.name}
                    onChange={(e) => patchItem(index, { name: e.target.value })}
                    placeholder={item.file.name}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor={`doc-version-${index}`}>Add as</Label>
                  <select
                    id={`doc-version-${index}`}
                    value={item.versionOf}
                    onChange={(e) => setVersionTarget(index, e.target.value)}
                    className="flex h-10 w-full rounded-lg border border-zinc-200 bg-white px-3 py-2 text-sm text-zinc-950 shadow-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950/15 dark:border-zinc-800 dark:bg-zinc-900/60 dark:text-zinc-50"
                  >
                    <option value="new">New document</option>
                    {existingDocs
                      .filter((d) => {
                        const typeOk =
                          (d.mediaTypes?.length ?? 0) === 0 ||
                          d.mediaTypes!.includes(mediaTypeFor(item.file.name));
                        return !claimedByOthers.has(d.documentId) && typeOk;
                      })
                      .map((d) => (
                        <option key={d.documentId} value={d.documentId}>
                          New version of: {d.name}
                        </option>
                      ))}
                  </select>
                </div>
              </div>
            );
          })}
          </div>

          {error && (
            <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">{error}</p>
          )}
          <div className="flex justify-end gap-2 pt-1">
            <Button variant="outline" onClick={() => onOpenChange(false)} className="cursor-pointer">
              Cancel
            </Button>
            <Button onClick={handleUpload} disabled={items.length === 0 || uploading} className="cursor-pointer disabled:cursor-not-allowed">
              {uploading && <Loader2 className="size-4 animate-spin" />}
              {uploading ? "Uploading…" : `Upload${items.length > 1 ? ` (${items.length})` : ""}`}
            </Button>
          </div>
        </div>
      </Dialog>
    </>
  );
}
