"use client";

import { useSyncExternalStore } from "react";

export interface AuthUser {
  userId: string;
  name: string;
  email: string;
  organizationId: string | null;
  role: "participant" | "org_admin" | "org_super_admin" | "super_admin";
  accessToken?: string;
  refreshToken?: string;
  /** True when the account authenticated with a generated temporary
   * password and must replace it before using the app. */
  passwordChangeRequired?: boolean;
}

const STORAGE_KEY = "docusama.auth.user";

interface AuthSnapshot {
  user: AuthUser | null;
  /** false until the client store has read localStorage (SSR/hydration pass). */
  ready: boolean;
}

// Cached snapshot objects: getSnapshot must return a stable identity until
// the state actually changes, or React re-renders in a loop.
const SERVER_SNAPSHOT: AuthSnapshot = { user: null, ready: false };
let clientSnapshot: AuthSnapshot | null = null;
const listeners = new Set<() => void>();

function ensureClientSnapshot(): AuthSnapshot {
  if (clientSnapshot === null) {
    let restored: AuthUser | null = null;
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) restored = JSON.parse(raw) as AuthUser;
    } catch {
      restored = null;
    }
    clientSnapshot = { user: restored, ready: true };
  }
  return clientSnapshot;
}

function notify() {
  listeners.forEach((l) => l());
}

export function getUser(): AuthUser | null {
  return ensureClientSnapshot().user;
}

export function setUser(next: AuthUser | null) {
  clientSnapshot = { user: next, ready: true };
  try {
    if (next) window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    else window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // storage unavailable; session-only auth
  }
  notify();
}

export function updateTokens(
  accessToken: string,
  refreshToken?: string,
  passwordChangeRequired?: boolean,
) {
  const current = getUser();
  if (!current) return;
  setUser({
    ...current,
    accessToken,
    refreshToken: refreshToken ?? current.refreshToken,
    passwordChangeRequired:
      passwordChangeRequired ?? current.passwordChangeRequired,
  });
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/**
 * Best-effort server-side logout: revokes the refresh-token family before
 * clearing local state. Network failures never block signing out locally.
 */
export async function logoutUser(): Promise<void> {
  const current = getUser();
  try {
    if (current?.refreshToken) {
      await fetch(`${API_BASE}/user/logout`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refreshToken: current.refreshToken }),
      });
    }
  } catch {
    // Local sign-out proceeds regardless; the refresh token still expires.
  } finally {
    setUser(null);
  }
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/**
 * Full auth state. `ready` is false during the SSR/hydration pass and flips
 * to true once localStorage has been read on the client. Guards must wait
 * for `ready` before treating `user === null` as "logged out", otherwise a
 * page reload redirects to /login even with a live session.
 */
export function useAuthState(): AuthSnapshot {
  return useSyncExternalStore(subscribe, ensureClientSnapshot, () => SERVER_SNAPSHOT);
}

/** Convenience: just the user (null during SSR/hydration). */
export function useAuth(): AuthUser | null {
  return useAuthState().user;
}

export function canUploadDocuments(user: AuthUser | null): boolean {
  // Mirrors the backend upload authorization (services/shared.py +
  // services/document_service.py): super admins cannot upload documents;
  // every other signed-in role can — org admins globally, workspace members
  // within their workspaces.
  if (!user) return false;
  return user.role !== "super_admin";
}
