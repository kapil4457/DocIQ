/** AI gateway/model config client — PLATFORM SUPER ADMIN ONLY. */

import { apiFetch } from "./api";

export interface GatewayEntry {
  id: string;
  name: string;
  displayName: string;
  baseUrl: string | null;
  isDefault: boolean;
  active: boolean;
  hasApiKey: boolean;
}

export interface ModelCatalogEntry {
  id: string;
  gatewayId: string;
  model: string;
  displayName: string;
  modality: "chat" | "embedding" | string;
  allowed: boolean;
  inputPerM: number | null;
  outputPerM: number | null;
}

export interface TaskChainEntry {
  task: string;
  source: string; // gateway | gateway-default
  chain: ({ gateway: string | null; provider: string | null; model: string } | null)[];
}

// --- gateways ---

export function fetchGateways(): Promise<{ gateways: GatewayEntry[] }> {
  return apiFetch("/admin/ai-gateways");
}

export function upsertGateway(input: {
  name: string;
  displayName: string;
  baseUrl?: string;
  apiKey?: string;
  isDefault?: boolean;
}): Promise<{ gateway: GatewayEntry }> {
  return apiFetch("/admin/ai-gateways", { method: "PUT", body: JSON.stringify(input) });
}

// --- models per gateway ---

export function fetchModels(gatewayId: string): Promise<{ models: ModelCatalogEntry[] }> {
  return apiFetch(`/admin/ai-gateways/${gatewayId}/models`);
}

export function upsertModel(gatewayId: string, input: {
  model: string;
  displayName: string;
  modality: string;
  inputPerM: number;
  outputPerM: number;
  allowed: boolean;
}): Promise<{ model: ModelCatalogEntry }> {
  return apiFetch(`/admin/ai-gateways/${gatewayId}/models`, {
    method: "PUT", body: JSON.stringify(input),
  });
}

export function setModelAllowed(modelId: string, allowed: boolean): Promise<{ model: ModelCatalogEntry }> {
  return apiFetch(`/admin/ai-gateways/models/${modelId}/allowed`, {
    method: "PUT", body: JSON.stringify({ allowed }),
  });
}

// --- per-org task chains (models from ANY gateway) ---

export interface OrgSummary {
  id: string;
  name: string;
}

export function fetchOrganizations(): Promise<{ organizations: OrgSummary[] }> {
  return apiFetch("/organization/list?page=1&pageSize=100");
}

export function fetchOrgTaskChains(orgId: string): Promise<{ tasks: TaskChainEntry[] }> {
  return apiFetch(`/admin/ai-gateways/organization/${orgId}/tasks`);
}

export function setOrgTaskChain(orgId: string, input: {
  task: string;
  primaryModelId: string;
  fallback1ModelId?: string | null;
  fallback2ModelId?: string | null;
}): Promise<{ task: string }> {
  return apiFetch(`/admin/ai-gateways/organization/${orgId}/tasks`, {
    method: "PUT", body: JSON.stringify(input),
  });
}

export function deleteOrgTaskChain(orgId: string, task: string): Promise<{ removed: boolean }> {
  return apiFetch(`/admin/ai-gateways/organization/${orgId}/tasks/${task}`, { method: "DELETE" });
}

export interface ModelWithGateway extends ModelCatalogEntry {
  gatewayName?: string;
}

export function deleteGateway(gatewayId: string): Promise<{ removed: boolean }> {
  return apiFetch(`/admin/ai-gateways/${gatewayId}`, { method: "DELETE" });
}
