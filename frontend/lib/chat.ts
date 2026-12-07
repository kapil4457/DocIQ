import { apiFetch } from "./api";
import { getUser } from "./auth";
import { notifyRateLimit, parseRetryAfter, RateLimitError } from "./rate-limit";

// ---- types (mirror backend dto/response/chat.py — snake_case on the wire) ----

export interface Citation {
  source_no: number;
  document_id: string;
  document_name: string;
  version_id: string;
  pages: number[];
  chunk_ids: string[];
  source_engine?: string | null;
  sub_query?: string;
}

export interface RetrievedSource {
  source_no: number;
  chunk_id: string;
  document_id: string;
  version_id: string;
  distance: number;
  pages: number[];
}

export interface ChatMessageDTO {
  id: string;
  role: "user" | "assistant";
  category: "query" | "answer" | "retrieval" | "tool_call" | "tool_result" | "system";
  content: string;
  citations: { sources: Citation[] } | null;
  metadata: Record<string, unknown> | null;
  intent: string | null;
  /** Set when the assistant asked a clarifying question (missing information). */
  needs_info: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  latency_ms: number | null;
  model: string | null;
  provider: string | null;
  status: "complete" | "degraded" | "failed";
  created_at: string;
}

export interface ConversationDTO {
  id: string;
  organization_id: string;
  workspace_id: string | null;
  user_id: string;
  title: string;
  created_at: string;
  message_count?: number;
}

export interface DocumentOption {
  documentId: string;
  name: string;
}

export interface SendMessageResponse {
  conversation_id: string;
  user_message_id: string;
  answer: ChatMessageDTO;
  citations: Citation[];
  retrieved: RetrievedSource[];
  message: string;
}

export class ChatStreamError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly statusCode?: number,
  ) {
    super(message);
    this.name = "ChatStreamError";
  }
}

// ---- API calls ----

export function createConversation(workspaceId: string | null, title: string) {
  return apiFetch<{ conversation: ConversationDTO; message: string }>("/chat/conversations", {
    method: "POST",
    body: JSON.stringify({ workspaceId, title }),
  });
}

export function listConversations(workspaceId?: string) {
  const suffix = workspaceId ? `?workspaceId=${workspaceId}` : "";
  return apiFetch<{ conversations: ConversationDTO[]; message: string }>(
    `/chat/conversations${suffix}`
  );
}

export function getMessages(conversationId: string) {
  return apiFetch<{
    conversation_id: string;
    messages: ChatMessageDTO[];
    message: string;
  }>(`/chat/conversations/${conversationId}/messages`);
}

export function deleteConversation(conversationId: string) {
  return apiFetch<{ conversation_id: string; deleted_messages: number; message: string }>(
    `/chat/conversations/${conversationId}`,
    { method: "DELETE" },
  );
}

export function sendMessage(conversationId: string, query: string, documentIds?: string[]) {
  return apiFetch<SendMessageResponse>(`/chat/conversations/${conversationId}/messages`, {
    method: "POST",
    body: JSON.stringify({ query, documentIds: documentIds?.length ? documentIds : null }),
  });
}

export interface AgentStep {
  label: string;
  detail?: string | null;
}

/** Streaming variant: consumes progress events and provisional answer drafts,
 * then resolves with the authoritative payload returned by the server. */
export async function streamChatMessage(
  conversationId: string,
  query: string,
  documentIds: string[] | undefined,
  onStep: (step: AgentStep) => void,
  onDraft: (content: string | null) => void,
  signal?: AbortSignal,
): Promise<SendMessageResponse> {
  const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
  const user = getUser();
  const res = await fetch(`${API_BASE}/chat/conversations/${conversationId}/messages/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(user?.accessToken ? { Authorization: `Bearer ${user.accessToken}` } : {}),
    },
    body: JSON.stringify({ query, documentIds: documentIds?.length ? documentIds : null }),
    signal,
  });

  if (!res.ok || !res.body) {
    if (res.status === 402) {
      let detail = "Monthly AI credits exhausted";
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch {}
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent("docusama:credits-exhausted"));
      }
      throw new Error(detail);
    }
    if (res.status === 429) {
      const retryAfter = parseRetryAfter(res);
      let detail = "Too many requests";
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch {}
      notifyRateLimit(retryAfter, "chat");
      throw new RateLimitError(detail, retryAfter);
    }
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {}
    throw new Error(detail);
  }

  // Minimal SSE parser: frames are "event: <type>\ndata: <json>\n\n".
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done: SendMessageResponse | null = null;
  const failureState: {
    value: { code: string; detail: string; statusCode?: number } | null;
  } = { value: null };

  const handleFrame = (eventType: string, data: string) => {
    try {
      const parsed = JSON.parse(data);
      if (eventType === "step") {
        onStep({ label: parsed.label, detail: parsed.detail });
      } else if (eventType === "draft") {
        if (parsed.reset) onDraft(null);
        else if (typeof parsed.content === "string") onDraft(parsed.content);
      } else if (eventType === "done") {
        // The SSE done payload uses `assistant`; the REST response uses
        // `answer` — normalize so both match SendMessageResponse.
        const p = parsed.payload ?? {};
        done = {
          conversation_id: p.conversation_id,
          user_message_id: p.user_message_id,
          answer: p.assistant,
          citations: p.citations ?? [],
          retrieved: p.retrieved ?? [],
          message: "",
        };
      } else if (eventType === "error") {
        if (parsed.status_code === 402 && typeof window !== "undefined") {
          window.dispatchEvent(new CustomEvent("docusama:credits-exhausted"));
        }
        failureState.value = {
          code: typeof parsed.code === "string" ? parsed.code : "request_failed",
          detail: typeof parsed.detail === "string"
            ? parsed.detail
            : "We couldn't complete your request. Please try again.",
          statusCode: typeof parsed.status_code === "number" ? parsed.status_code : undefined,
        };
      }
    } catch {
      // malformed frame — ignore
    }
  };

  try {
    while (true) {
      const { value, done: streamDone } = await reader.read();
      if (streamDone) break;
      buffer += decoder.decode(value, { stream: true });
      let sep: number;
      while ((sep = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        let eventType = "";
        let data = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventType = line.slice(6).trim();
          else if (line.startsWith("data:")) data += line.slice(5).trim();
        }
        if (eventType) handleFrame(eventType, data);
      }
    }
  } finally {
    reader.releaseLock();
  }

  if (failureState.value) {
    const failure = failureState.value;
    throw new ChatStreamError(failure.detail, failure.code, failure.statusCode);
  }
  if (!done) throw new Error("Stream ended without a response");
  return done;
}

export function listWorkspaceDocuments(workspaceId: string, page = 1, pageSize = 100) {
  // includeGlobal mirrors the retrieval scope of a workspace-scoped
  // conversation: the workspace's documents PLUS org-global ones.
  return apiFetch<{
    documents: (DocumentOption & { mediaTypes: string[] })[];
    total: number;
  }>(`/document/list?workspaceId=${workspaceId}&includeGlobal=true&page=${page}&pageSize=${pageSize}`);
}

export function listGlobalDocuments(page = 1, pageSize = 100) {
  return apiFetch<{
    documents: (DocumentOption & { mediaTypes: string[] })[];
    total: number;
  }>(`/document/global?page=${page}&pageSize=${pageSize}`);
}
