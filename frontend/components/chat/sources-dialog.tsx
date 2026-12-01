"use client";

import { FileText } from "lucide-react";
import {
  Dialog,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogClose,
} from "@/components/ui/dialog";
import type { Citation } from "@/lib/chat";

export type SourcesDialogState = {
  title: string;
  citations: Citation[];
} | null;

/**
 * Sources dialog — deliberately minimal for end users: one row per unique
 * document with the relevant page numbers. No chunk ids, versions, distances
 * or engine internals (those stay in the database for support/debugging).
 */
export function SourcesDialog({
  state,
  onOpenChange,
}: {
  state: SourcesDialogState;
  onOpenChange: (open: boolean) => void;
}) {
  const open = state !== null;
  const groups = state
    ? Object.entries(
        state.citations.reduce<Record<string, Set<number>>>((acc, c) => {
          (acc[c.document_name] ??= new Set<number>());
          for (const p of c.pages) acc[c.document_name].add(p);
          return acc;
        }, {})
      ).map(([name, pages]) => ({
        name,
        pages: [...pages].sort((a, b) => a - b),
      }))
    : [];

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogHeader>
        <DialogTitle>{state?.title ?? "Sources"}</DialogTitle>
        <DialogDescription>Documents this answer came from.</DialogDescription>
      </DialogHeader>
      <DialogClose onClose={() => onOpenChange(false)} />
      <div className="max-h-[50vh] space-y-2 overflow-y-auto pr-1">
        {groups.length === 0 ? (
          <p className="text-sm text-zinc-500 dark:text-zinc-400">
            This answer was not grounded in any document content.
          </p>
        ) : (
          groups.map((g) => (
            <div
              key={g.name}
              className="flex items-center justify-between gap-2 rounded-xl border border-zinc-200/80 bg-zinc-50/60 p-3 dark:border-zinc-800 dark:bg-zinc-800/40"
            >
              <span className="flex items-center gap-2 text-sm font-medium text-zinc-950 dark:text-zinc-50">
                <FileText className="size-3.5 shrink-0 text-zinc-400" />
                {g.name}
              </span>
              {g.pages.length > 0 && (
                <span className="text-[11px] text-zinc-500 dark:text-zinc-400">
                  page{g.pages.length === 1 ? "" : "s"} {g.pages.join(", ")}
                </span>
              )}
            </div>
          ))
        )}
      </div>
    </Dialog>
  );
}
