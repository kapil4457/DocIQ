import { apiFetch } from "./api";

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
