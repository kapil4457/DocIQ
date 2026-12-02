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
          const entry = acc[c.document_name] ??= new Set<number>();
          // Defensive: some citations have no pages at all (chunk-level
          // sources like CSV tables) — render those without a page label
          // instead of "page undefined".
          for (const p of c.pages ?? []) {
            if (typeof p === "number") entry.add(p);
          }
          return acc;
        }, {})
      ).map(([name, pages]) => {
        const sorted = [...pages].sort((a, b) => a - b);
        // No valid pages at all (e.g. chunk-level sources like CSV tables):
        // render the row without a page label instead of "page undefined".
        if (sorted.length === 0) return { name, pages: [] as string[] };
        // Compress consecutive pages into ranges: 1, 3, 4, 5 -> "1, 3-5"
        const parts: string[] = [];
        let rangeStart = sorted[0];
        let prev = sorted[0];
        for (const p of sorted.slice(1)) {
          if (p === prev + 1) {
            prev = p;
            continue;
          }
          parts.push(rangeStart === prev ? `${rangeStart}` : `${rangeStart}-${prev}`);
          rangeStart = p;
          prev = p;
        }
        parts.push(rangeStart === prev ? `${rangeStart}` : `${rangeStart}-${prev}`);
        return { name, pages: parts };
      })
    : [];

  return (
    <Dialog open={open} onOpenChange={onOpenChange} contentClassName="max-w-lg">
      <DialogHeader>
        <DialogTitle>{state?.title ?? "Sources"}</DialogTitle>
        <DialogDescription>Documents this answer came from.</DialogDescription>
      </DialogHeader>
      <DialogClose onClose={() => onOpenChange(false)} />
      <div className="scrollbar-slim max-h-[50vh] space-y-2 overflow-x-hidden overflow-y-auto pr-1">
        {groups.length === 0 ? (
          <p className="text-sm text-zinc-500 dark:text-zinc-400">
            This answer was not grounded in any document content.
          </p>
        ) : (
          groups.map((g) => (
            <div
              key={g.name}
              className="flex items-start justify-between gap-3 rounded-xl border border-zinc-200/80 bg-zinc-50/60 p-3 dark:border-zinc-800 dark:bg-zinc-800/40"
            >
              <span className="flex min-w-0 items-center gap-2 text-sm font-medium text-zinc-950 dark:text-zinc-50">
                <FileText className="size-3.5 shrink-0 text-zinc-400" />
                <span className="min-w-0 break-words" title={g.name}>
                  {g.name}
                </span>
              </span>
              {g.pages.length > 0 && (
                <span className="shrink-0 text-[11px] text-zinc-500 dark:text-zinc-400">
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
