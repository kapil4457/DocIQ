"use client";

import { Suspense, use, useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import {
    Plug,
  ArrowDown,
  ChevronDown,
  FileText,
  Loader2,
  Send,
  Sparkles,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import {
  Dialog,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogClose,
} from "@/components/ui/dialog";
import { useAuthState } from "@/lib/auth";
import {
  deleteConversation,
  getMessages,
  listGlobalDocuments,
  listWorkspaceDocuments,
  streamChatMessage,
  ChatStreamError,
  type AgentStep,
  type ChatMessageDTO,
  type DocumentOption,
} from "@/lib/chat";
import { useToastHelpers } from "@/components/ui/toast";
import { SourcesDialog, type SourcesDialogState } from "@/components/chat/sources-dialog";
import { Markdown } from "@/components/chat/markdown";

export default function ConversationPage({
  params,
}: PageProps<"/chat/[conversationId]">) {
  return (
    <Suspense
      fallback={
        <div className="flex flex-1 items-center justify-center">
          <Loader2 className="size-6 animate-spin text-zinc-400" />
        </div>
      }
    >
      <ConversationPageContent params={params} />
    </Suspense>
  );
}

function ConversationPageContent({
  params,
}: {
  params: Promise<{ conversationId: string }>;
}) {
  const { conversationId } = use(params);
  return <ConversationInner key={conversationId} conversationId={conversationId} />;
}

function ConversationInner({ conversationId }: { conversationId: string }) {
  const router = useRouter();
  const { user, ready } = useAuthState();
  const inputRef = useRef<HTMLInputElement>(null);
  const streamAbortRef = useRef<AbortController | null>(null);

  const [messages, setMessages] = useState<ChatMessageDTO[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [input, setInput] = useState("");
  const [docOptions, setDocOptions] = useState<DocumentOption[] | null>(null);
  const [docFilterOpen, setDocFilterOpen] = useState(false);
  const [selectedDocIds, setSelectedDocIds] = useState<Set<string>>(new Set());
  const [sourcesState, setSourcesState] = useState<SourcesDialogState>(null);
  const [conversationScope, setConversationScope] = useState<{
    workspaceId: string | null;
    title: string;
  } | null>(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  // Realtime agentic trail (thinking timeline): live during streaming,
  // persisted per answer message afterwards.
  const stepsRef = useRef<AgentStep[]>([]);
  const [liveSteps, setLiveSteps] = useState<AgentStep[]>([]);
  const [liveThinkingOpen, setLiveThinkingOpen] = useState(false);
  const [liveAnswer, setLiveAnswer] = useState("");
  const [stepsByMessage, setStepsByMessage] = useState<Record<string, AgentStep[]>>({});
  const [openThinking, setOpenThinking] = useState<Record<string, boolean>>({});
  const { success, error: toastError } = useToastHelpers();

  useEffect(() => {
    return () => {
      streamAbortRef.current?.abort();
      streamAbortRef.current = null;
    };
  }, [conversationId]);

  const handleDelete = async () => {
    setDeleting(true);
    streamAbortRef.current?.abort();
    try {
      const res = await deleteConversation(conversationId);
      success("Conversation deleted", res.message);
      router.push("/chat");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to delete conversation";
      toastError("Failed", msg);
    } finally {
      setDeleting(false);
      setDeleteOpen(false);
    }
  };

  useEffect(() => {
    if (!ready) return; // wait for localStorage hydration before guarding
    if (!user) {
      router.replace("/login");
      return;
    }
    getMessages(conversationId)
      .then(async (res) => {
        setMessages(res.messages);
        // Conversation scope/title come from the conversations list normally;
        // the messages payload doesn't include them, so fetch the list once
        // for the header. Failure is non-fatal.
        try {
          const { listConversations } = await import("@/lib/chat");
          const list = await listConversations();
          const convo = list.conversations.find((c) => c.id === conversationId);
          if (convo) {
            setConversationScope({ workspaceId: convo.workspace_id, title: convo.title });
          }
        } catch {
          // non-fatal
        }
      })
      .catch((err) =>
        setLoadError(err instanceof Error ? err.message : "Failed to load conversation")
      )
      .finally(() => undefined);
  }, [user, ready, conversationId, router]);

  const scope = conversationScope?.workspaceId ?? null;

  // Document options for the filter (scope-aware).
  useEffect(() => {
    if (conversationScope === null) return;
    (scope ? listWorkspaceDocuments(scope) : listGlobalDocuments())
      .then((res) => setDocOptions(res.documents))
      .catch(() => setDocOptions([]));
  }, [scope, conversationScope]);

  const containerRef = useRef<HTMLDivElement>(null);
  // "Stick to bottom": true while the user is at (or near) the bottom of the
  // message list — new messages auto-scroll; scrolled-up users get a
  // "response ready" pill instead of a forced scroll.
  const stickToBottomRef = useRef(true);
  const didInitialScroll = useRef(false);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);

  const scrollToBottom = useCallback((smooth = true) => {
    const el = containerRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: smooth ? "smooth" : "auto" });
  }, []);

  const handleScroll = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    stickToBottomRef.current = atBottom;
    if (atBottom) setShowJumpToLatest(false);
  }, []);

  const jumpToLatest = useCallback(() => {
    stickToBottomRef.current = true;
    setShowJumpToLatest(false);
    scrollToBottom(true);
  }, [scrollToBottom]);

  useEffect(() => {
    if (messages === null) return;
    if (!didInitialScroll.current) {
      // Initial load: avatars/markdown settle async — scroll instantly now
      // and again after the next paint so the last message is fully visible.
      didInitialScroll.current = true;
      stickToBottomRef.current = true;
      requestAnimationFrame(() => {
        scrollToBottom(false);
        requestAnimationFrame(() => scrollToBottom(false));
      });
    } else if (stickToBottomRef.current) {
      scrollToBottom();
    }
  }, [messages, scrollToBottom]);

  useEffect(() => {
    if (!liveAnswer || !stickToBottomRef.current) return;
    requestAnimationFrame(() => scrollToBottom(false));
  }, [liveAnswer, scrollToBottom]);

  const handleSend = async () => {
    const query = input.trim();
    if (!query || pending) return;
    setInput("");
    setPending(true);
    // The user just initiated a turn — snap to the bottom and stay there so
    // their question and the incoming answer are always in view.
    stickToBottomRef.current = true;
    setShowJumpToLatest(false);
    const localId = `local-${Date.now()}`;
    setMessages((prev) => [
      ...(prev ?? []),
      {
        id: localId,
        role: "user",
        category: "query",
        content: query,
        citations: null,
        metadata: null,
        intent: null,
        needs_info: null,
        prompt_tokens: null,
        completion_tokens: null,
        latency_ms: null,
        model: null,
        provider: null,
        status: "complete",
        created_at: new Date().toISOString(),
      },
    ]);
    scrollToBottom();
    // Realtime agentic trail: events stream in via SSE; the collected list is
    // attached to the answer message so the timeline stays inspectable.
    stepsRef.current = [];
    setLiveSteps([]);
    setLiveThinkingOpen(false);
    const streamController = new AbortController();
    streamAbortRef.current = streamController;
    try {
      const res = await streamChatMessage(
        conversationId,
        query,
        selectedDocIds.size ? [...selectedDocIds] : undefined,
        (step) => {
          stepsRef.current = [...stepsRef.current, step];
          setLiveSteps(stepsRef.current);
        },
        (content) => {
          setLiveAnswer((current) => content === null ? "" : current + content);
        },
        streamController.signal,
      );
      // Local optimistic user message is replaced by the server history on
      // next load; append the retrieval + answer messages from the response.
      const retrievalMessage: ChatMessageDTO = {
        id: `retrieval-${res.answer.id}`,
        role: "assistant",
        category: "retrieval",
        content: "[retrieval record]",
        citations: null,
        metadata: {
          retrieval: {
            chunks_found: res.retrieved.length,
            sources: res.retrieved,
          },
        },
        intent: res.answer.intent,
        needs_info: res.answer.needs_info ?? null,
        prompt_tokens: null,
        completion_tokens: null,
        latency_ms: null,
        model: null,
        provider: null,
        status: "complete",
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [
        // Keep the optimistic user message, adopting the server's id so it
        // matches a future history reload.
        ...(prev ?? []).map((m) => (m.id === localId ? { ...m, id: res.user_message_id } : m)),
        retrievalMessage,
        res.answer,
      ]);
      // Attach the streamed trail to the answer (persisted in the answer's
      // metadata too, so it survives reloads).
      if (stepsRef.current.length > 0) {
        setStepsByMessage((prev) => ({ ...prev, [res.answer.id]: stepsRef.current }));
        setOpenThinking((prev) => ({ ...prev, [res.answer.id]: false }));
      }
      setLiveSteps([]);
      setLiveThinkingOpen(false);
      setLiveAnswer("");
      if (stickToBottomRef.current) {
        scrollToBottom();
      } else {
        // The user scrolled up while the answer was generating — surface a
        // "response ready" pill instead of yanking them to the bottom.
        setShowJumpToLatest(true);
      }
    } catch (err) {
      if (streamController.signal.aborted) return;
      // Surface the error to the user immediately — clear the thinking
      // timeline, show the message, then reload authoritative history.
      const msg = err instanceof Error ? err.message : "Failed to send";
      setLiveSteps([]);
      setLiveThinkingOpen(false);
      setLiveAnswer("");
      if (!(err instanceof ChatStreamError && err.code === "generation_unavailable")) {
        toastError("Generation failed", msg);
      }
      try {
        const res = await getMessages(conversationId);
        setMessages(res.messages);
        setLoadError(msg);
      } catch {
        setLoadError(msg);
      }
    } finally {
      if (streamAbortRef.current === streamController) {
        streamAbortRef.current = null;
        setPending(false);
        setLiveSteps([]);
        setLiveThinkingOpen(false);
        setLiveAnswer("");
        inputRef.current?.focus();
      }
    }
  };

  if (loadError && messages === null) {
    return (
      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-8">
        <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-400">
          {loadError}
        </p>
        <p className="mt-3 text-sm text-zinc-500 dark:text-zinc-400">
          <Link href="/chat" className="underline">
            Back to conversations
          </Link>
        </p>
      </main>
    );
  }

  const visible = messages ?? [];

  return (
    <main className="mx-auto flex h-[calc(100dvh_-_3.5rem_-_1px)] w-full max-w-3xl flex-col overflow-hidden px-4 pb-4 pt-6">
      <header className="mb-4 flex items-center justify-between">
        <div className="min-w-0">
          <h1 className="truncate text-lg font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
            {conversationScope?.title ?? "Conversation"}
          </h1>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            {conversationScope?.workspaceId ? "Workspace documents + global" : "Global documents"}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="ghost"
            size="sm"
            aria-label="Delete conversation"
            className="cursor-pointer text-zinc-500 hover:bg-red-50 hover:text-red-600 dark:text-zinc-400 dark:hover:bg-red-950/40 dark:hover:text-red-400"
            onClick={() => setDeleteOpen(true)}
          >
            <Trash2 className="size-4" />
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="cursor-pointer"
            onClick={() => setDocFilterOpen((v) => !v)}
          >
            <SlidersHorizontal className="size-4" />
            Documents
            {selectedDocIds.size > 0 && (
              <Badge className="bg-zinc-950 text-zinc-50 dark:bg-zinc-100 dark:text-zinc-950">
                {selectedDocIds.size}
              </Badge>
            )}
          </Button>
        </div>
      </header>

      <Dialog open={deleteOpen} onOpenChange={(v) => !v && setDeleteOpen(false)}>
        <DialogHeader>
          <DialogTitle>Delete conversation</DialogTitle>
          <DialogDescription>
            This permanently deletes this conversation and its entire message
            history. This cannot be undone.
          </DialogDescription>
        </DialogHeader>
        <DialogClose onClose={() => setDeleteOpen(false)} />
        <div className="flex justify-end gap-2 pt-1">
          <Button variant="outline" onClick={() => setDeleteOpen(false)} className="cursor-pointer">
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

      {docFilterOpen && (
        <DocumentFilter
          options={docOptions}
          selected={selectedDocIds}
          onToggle={(id) =>
            setSelectedDocIds((prev) => {
              const next = new Set(prev);
              if (next.has(id)) next.delete(id);
              else next.add(id);
              return next;
            })
          }
          onClear={() => setSelectedDocIds(new Set())}
        />
      )}

      <div
        ref={containerRef}
        onScroll={handleScroll}
        className="scrollbar-slim min-h-0 flex-1 space-y-4 overflow-y-auto py-2 pr-1.5"
      >
        {visible.length === 0 && !pending && (
          <div className="mt-16 flex flex-col items-center gap-3 text-center">
            <Sparkles className="size-8 text-zinc-300 dark:text-zinc-700" />
            <p className="text-sm text-zinc-500 dark:text-zinc-400">
              Hi, I&apos;m DocuMate — ask me anything about your documents.
              Answers are grounded in the latest available versions with
              citations.
            </p>
          </div>
        )}

        {visible.map((m) => {
          // Retrieval audit rows and agentic tool interactions stay in the
          // database for support, but are not rendered — the end-user UI
          // stays clean.
          if (m.category === "retrieval" || m.category === "tool_call" || m.category === "tool_result") {
            return null;
          }

          if (m.role === "user") {
            return (
              <div key={m.id} className="flex justify-end">
                <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-zinc-950 px-4 py-2.5 text-sm break-words text-zinc-50 animate-in rise-in-sm duration-300 ease-out-soft dark:bg-zinc-100 dark:text-zinc-950">
                  {m.content}
                </div>
              </div>
            );
          }

          // assistant answer
          const citations = m.citations?.sources ?? [];
          // Unique citations = distinct documents across all citations.
          const uniqueCitations = [
            ...new Map(citations.map((c) => [c.document_id, c])).values(),
          ];
          // Persistent thinking trail: streamed this session, or rebuilt from
          // the answer row's persisted metadata after a reload.
          const trail: AgentStep[] =
            stepsByMessage[m.id] ??
            ((m.metadata?.agent_steps as AgentStep[] | undefined) ?? []);
          return (
            <div key={m.id} className="space-y-1.5">
              {trail.length > 0 && (
                <div className="pl-1">
                  <button
                    type="button"
                    onClick={() =>
                      setOpenThinking((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                    }
                    className="flex cursor-pointer items-center gap-1.5 rounded-full border border-zinc-200/70 px-2.5 py-1 text-[11px] text-zinc-500 transition-colors hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-800"
                    aria-expanded={!!openThinking[m.id]}
                  >
                    <Sparkles className="size-3" />
                    Response trail
                    <ChevronDown
                      className={`size-3 transition-transform duration-200 ${openThinking[m.id] ? "rotate-180" : ""}`}
                    />
                  </button>
                  {openThinking[m.id] && (
                    <div className="mt-1.5 animate-in fade-in slide-in-from-top-1 duration-200 ease-out-soft">
                      <ThinkingTimeline steps={trail} />
                    </div>
                  )}
                </div>
              )}
              <div className="flex justify-start">
                <div
                  className={`max-w-[85%] rounded-2xl rounded-bl-sm border px-4 py-2.5 text-sm leading-relaxed break-words animate-in rise-in-sm duration-300 ease-out-soft ${
                    m.status === "failed"
                      ? "border-red-200 bg-red-50 text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
                      : "border-zinc-200/80 bg-white text-zinc-950 dark:border-zinc-800 dark:bg-zinc-800/50 dark:text-zinc-50"
                  }`}
                >
                  <Markdown>{stripCitationMarkers(m.content)}</Markdown>
                  {(() => {
                    const mcpTools = (m.metadata?.mcp_tools as string[] | undefined) ?? [];
                    return mcpTools.length > 0 ? (
                      <div className="mt-2 flex items-center gap-2 rounded-lg border border-emerald-200/70 bg-emerald-50/70 px-3 py-1.5 dark:border-emerald-900/60 dark:bg-emerald-950/40">
                        <Plug className="mt-0.5 size-3 shrink-0 text-emerald-600 dark:text-emerald-400" />
                        <p className="text-[11px] text-emerald-700 dark:text-emerald-300">
                          Generated via MCP: {mcpTools.join(', ')}
                        </p>
                      </div>
                    ) : null;
                  })()}
                  {m.needs_info && (
                    <div className="mt-2 flex items-start gap-2 rounded-lg border border-indigo-200/70 bg-indigo-50/70 px-3 py-2 dark:border-indigo-900/60 dark:bg-indigo-950/40">
                      <Sparkles className="mt-0.5 size-3.5 shrink-0 text-indigo-500 dark:text-indigo-400" />
                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wide text-indigo-600 dark:text-indigo-400">
                          Need more information
                        </p>
                        <p className="mt-0.5 text-sm text-indigo-900 dark:text-indigo-200">
                          {m.needs_info}
                        </p>
                      </div>
                    </div>
                  )}
                  {m.status === "degraded" && (
                    <p className="mt-2 rounded-lg bg-amber-50 px-2 py-1 text-[11px] text-amber-700 dark:bg-amber-950/40 dark:text-amber-400">
                      Some sources could not be matched to the answer — showing all sources.
                    </p>
                  )}
                </div>
              </div>
              {uniqueCitations.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 pl-1">
                  {m.latency_ms !== null && (
                    <span className="text-[10px] text-zinc-400 dark:text-zinc-500">
                      {(m.latency_ms / 1000).toFixed(1)}s
                    </span>
                  )}
                  <button
                    onClick={() =>
                      setSourcesState({ title: "Citations", citations })
                    }
                    className="flex cursor-pointer items-center gap-1 rounded-full border border-zinc-200/80 px-2 py-0.5 text-[10px] text-zinc-500 transition-colors hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-800"
                  >
                    <FileText className="size-3" />
                    Citations ({uniqueCitations.length})
                  </button>
                </div>
              )}
            </div>
          );
        })}

        {pending && (
          <div className="flex justify-start">
            <div className="max-w-[85%] rounded-2xl rounded-bl-sm border border-zinc-200/80 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-800/50">
              <button
                type="button"
                onClick={() => setLiveThinkingOpen((v) => !v)}
                className="flex w-full cursor-pointer items-center gap-2 text-left"
                aria-expanded={liveThinkingOpen}
              >
                {liveSteps.length === 0 ? (
                  <Loader2 className="size-4 animate-spin text-zinc-400" />
                ) : (
                  <span className="relative flex size-2 shrink-0">
                    <span className="absolute inline-flex size-2 animate-ping rounded-full bg-emerald-400 opacity-60" />
                    <span className="relative inline-flex size-2 rounded-full bg-emerald-500" />
                  </span>
                )}
                <span className="min-w-0 flex-1 overflow-hidden text-ellipsis whitespace-nowrap text-sm text-zinc-500 dark:text-zinc-400">
                  {liveSteps.length > 0 ? (
                    <>
                      <span className="align-middle">{liveSteps[liveSteps.length - 1].label}</span>
                      {liveSteps[liveSteps.length - 1].detail && (
                        <span className="ml-1.5 text-zinc-400 dark:text-zinc-500">
                          · {liveSteps[liveSteps.length - 1].detail}
                        </span>
                      )}
                    </>
                  ) : (
                    "Thinking…"
                  )}
                </span>
                <ChevronDown className={`size-3.5 shrink-0 text-zinc-400 transition-transform duration-200 ${liveThinkingOpen ? "rotate-180" : ""}`} />
              </button>
              {liveThinkingOpen && liveSteps.length > 1 && (
                <div className="animate-in fade-in slide-in-from-top-1 duration-200 ease-out-soft mt-3">
                  <ThinkingTimeline steps={liveSteps.slice(0, -1)} />
                </div>
              )}
            </div>
          </div>
        )}
        {pending && liveAnswer && (
          <div className="flex justify-start">
            <div className="max-w-[85%] rounded-2xl rounded-bl-sm border border-zinc-200/80 bg-white px-4 py-2.5 text-sm leading-relaxed break-words dark:border-zinc-800 dark:bg-zinc-800/50">
              <p className="mb-1 text-[10px] text-zinc-400">Draft · validating</p>
              <Markdown>{stripCitationMarkers(liveAnswer)}</Markdown>
            </div>
          </div>
        )}
      </div>

      <div className="sticky bottom-0 mt-2 bg-gradient-to-t from-zinc-50 via-zinc-50 to-transparent pb-0 pt-2 dark:from-zinc-950 dark:via-zinc-950">
        {showJumpToLatest && (
          <div className="absolute -top-11 left-1/2 z-10 -translate-x-1/2 animate-in fade-in slide-in-from-bottom-2 duration-200">
            <button
              type="button"
              onClick={jumpToLatest}
              className="flex cursor-pointer items-center gap-1.5 rounded-full border border-zinc-200/80 bg-white px-3.5 py-1.5 text-xs font-medium text-zinc-700 shadow-lg transition-colors hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-800/50 dark:text-zinc-200 dark:hover:bg-zinc-800"
            >
              Response ready
              <ArrowDown className="size-3.5" />
            </button>
          </div>
        )}
        <div className="flex items-center gap-2 rounded-2xl border border-zinc-200/80 bg-white p-2 shadow-sm dark:border-zinc-800 dark:bg-zinc-800/50">
          <Input
            ref={inputRef}
            placeholder="Ask about your documents…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            disabled={pending}
            maxLength={2000}
            className="border-0 shadow-none focus-visible:ring-0 dark:bg-transparent"
          />
          <Button
            size="icon"
            onClick={handleSend}
            disabled={pending || !input.trim()}
            className="cursor-pointer disabled:cursor-not-allowed"
            aria-label="Send"
          >
            <Send className="size-4" />
          </Button>
        </div>
      </div>

      <SourcesDialog state={sourcesState} onOpenChange={(o) => !o && setSourcesState(null)} />
    </main>
  );
}

/** Strips [1] / [1, 3] citation markers from stored answers (legacy rows).
 * Newlines and structure are preserved — answers render as markdown. */
function stripCitationMarkers(content: string): string {
  return content.replace(/\[\s*\d{1,2}(?:\s*,\s*\d{1,2})*\s*\]/g, "").replace(/[ \t]{2,}/g, " ");
}

/** Sleek high-level agentic timeline: one line per step, label + short
 * detail. The last step pulses while the turn is still running. */
function ThinkingTimeline({ steps, active = false }: { steps: AgentStep[]; active?: boolean }) {
  return (
    <ol className="relative space-y-1.5 border-l border-zinc-200/70 pl-3 text-xs dark:border-zinc-700/60">
      {steps.map((s, i) => {
        const isLast = i === steps.length - 1;
        return (
          <li key={i} className="relative">
            <span
              className={`absolute -left-[18px] mt-1 block size-1.5 rounded-full ${
                active && isLast
                  ? "bg-emerald-500 animate-pulse"
                  : "bg-zinc-300 dark:bg-zinc-600"
              }`}
            />
            <p className="leading-snug text-zinc-700 dark:text-zinc-300">
              {s.label}
              {s.detail && (
                <span className="ml-1.5 break-all text-zinc-400 dark:text-zinc-500">
                  · {s.detail}
                </span>
              )}
            </p>
          </li>
        );
      })}
    </ol>
  );
}

function DocumentFilter({
  options,
  selected,
  onToggle,
  onClear,
}: {
  options: DocumentOption[] | null;
  selected: Set<string>;
  onToggle: (id: string) => void;
  onClear: () => void;
}) {
  return (
    <div className="mb-3 rounded-2xl border border-zinc-200/80 bg-white p-3 dark:border-zinc-800 dark:bg-zinc-800/50">
      <div className="mb-2 flex items-center justify-between">
        <p className="text-xs font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
          Search scope
        </p>
        {selected.size > 0 && (
          <button
            onClick={onClear}
            className="cursor-pointer text-xs text-zinc-500 underline hover:text-zinc-700 dark:text-zinc-400"
          >
            Clear ({selected.size} selected)
          </button>
        )}
      </div>
      {options === null ? (
        <Loader2 className="size-4 animate-spin text-zinc-400" />
      ) : options.length === 0 ? (
        <p className="text-sm text-zinc-400">No documents available yet.</p>
      ) : (
        <div className="scrollbar-slim flex max-h-40 flex-wrap gap-1.5 overflow-y-auto pr-1">
          {options.map((d) => {
            const active = selected.has(d.documentId);
            return (
              <button
                key={d.documentId}
                onClick={() => onToggle(d.documentId)}
                className={`flex max-w-full cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors ${
                  active
                    ? "border-zinc-950 bg-zinc-950 text-zinc-50 dark:border-zinc-100 dark:bg-zinc-100 dark:text-zinc-950"
                    : "border-zinc-200 text-zinc-600 hover:bg-zinc-50 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                }`}
              >
                <FileText className="size-3" />
                <span className="max-w-52 truncate">{d.name}</span>
              </button>
            );
          })}
        </div>
      )}
      <p className="mt-2 text-[11px] text-zinc-400 dark:text-zinc-500">
        {selected.size === 0
          ? "All documents in scope are searched."
          : `Restricted to ${selected.size} selected document${selected.size === 1 ? "" : "s"}.`}
      </p>
    </div>
  );
}
