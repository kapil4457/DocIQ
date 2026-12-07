"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
    Coins, MessageSquare, FolderOpen, LogIn, LogOut, ChevronDown, FileText, Building2, Users, Sparkles, UserRound, Settings, BookOpen, Menu, X, Sun, Moon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useAuth, setUser, canUploadDocuments, type AuthUser } from "@/lib/auth";
import { resolvedTheme, setThemeMode } from "@/lib/theme";

type NavItem = {
  href: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  visible: (user: AuthUser | null) => boolean;
};

const NAV_ITEMS: NavItem[] = [
  {
    href: "/workspaces",
    label: "Workspaces",
    icon: FolderOpen,
    visible: (user) => !!user && user.role !== "super_admin",
  },
  {
    href: "/chat",
    label: "Chat",
    icon: Sparkles,
    visible: (user) => !!user && !!user.organizationId,
  },
  {
    href: "/doc-guide",
    label: "Doc Guide",
    icon: BookOpen,
    visible: (user) => canUploadDocuments(user),
  },
  {
    href: "/admin/ai-gateways",
    label: "AI Gateways",
    icon: Coins,
    visible: (user) => user?.role === "super_admin",
  },
  {
    href: "/manage-organizations",
    label: "Manage Organizations",
    icon: Building2,
    visible: (user) => user?.role === "super_admin",
  },
  {
    href: "/my-organization",
    label: "My Organization",
    icon: Users,
    visible: (user) => user?.role === "org_super_admin",
  },
  {
    href: "/global-documents",
    label: "Global Documents",
    icon: FileText,
    visible: (user) =>
      user?.role === "org_admin" ||
      user?.role === "org_super_admin" ||
      user?.role === "participant",
  },
];

export function Navbar() {
  const user = useAuth();
  const [accountOpen, setAccountOpen] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const items = NAV_ITEMS.filter((item) => item.visible(user));

  // Close both menus when any nav link is activated.
  const closeMenus = () => {
    setMobileOpen(false);
    setAccountOpen(false);
  };

  return (
    <header className="sticky top-0 z-40 border-b border-zinc-200/60 bg-white/70 backdrop-blur-xl dark:border-zinc-800/60 dark:bg-zinc-950/70">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4">
        <Link href="/" className="flex shrink-0 items-center gap-2 font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          <span className="flex size-7 items-center justify-center rounded-lg bg-zinc-950 text-zinc-50 dark:bg-zinc-50 dark:text-zinc-950">
            <MessageSquare className="size-4" />
          </span>
          DocuSama
        </Link>

        {/* Desktop nav */}
        <nav className="hidden items-center gap-1.5 md:flex">
          {items.map((item) => (
            <Link key={item.href} href={item.href} onClick={closeMenus}>
              <Button variant="ghost" size="sm" className="cursor-pointer">
                <item.icon className="size-4" />
                {item.label}
              </Button>
            </Link>
          ))}
          <ThemeToggle />
          {user ? (
            <AccountButton user={user} open={accountOpen} onOpenChange={setAccountOpen} />
          ) : (
            <AuthButtons />
          )}
        </nav>

        {/* Mobile: account + hamburger */}
        <div className="flex items-center gap-1 md:hidden">
          {user ? (
            <AccountButton user={user} open={accountOpen} onOpenChange={setAccountOpen} />
          ) : (
            <Link href="/login">
              <Button size="sm" className="cursor-pointer">
                <LogIn className="size-4" />
              </Button>
            </Link>
          )}
          <ThemeToggle />
          <Button
            variant="ghost"
            size="sm"
            aria-expanded={mobileOpen}
            aria-label="Toggle navigation menu"
            className="cursor-pointer"
            onClick={() => setMobileOpen((v) => !v)}
          >
            {mobileOpen ? <X className="size-4" /> : <Menu className="size-4" />}
          </Button>
        </div>
      </div>

      {/* Mobile menu panel */}
      {mobileOpen && (
        <div className="border-t border-zinc-200/60 bg-white/95 backdrop-blur-xl md:hidden dark:border-zinc-800/60 dark:bg-zinc-950/95">
          <nav className="mx-auto flex max-w-6xl flex-col gap-0.5 px-4 py-2">
            {items.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                onClick={closeMenus}
                className="flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium text-zinc-700 transition-colors hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800"
              >
                <item.icon className="size-4 text-zinc-400" />
                {item.label}
              </Link>
            ))}
          </nav>
        </div>
      )}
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
          <div className="absolute right-0 z-50 mt-2 w-60 rounded-xl border border-zinc-200/80 bg-white p-1.5 shadow-xl dark:border-zinc-700 dark:bg-zinc-800 origin-top-right animate-in drop-in duration-200 ease-out-soft">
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

function ThemeToggle() {
  // The icon mirrors the .dark class on <html> (set pre-hydration by the
  // layout script). Initialized lazily so the first client render shows the
  // real mode; suppressHydrationWarning absorbs the prerender difference.
  const [resolved, setResolved] = useState<"dark" | "light">(() => resolvedTheme());

  useEffect(() => {
    const observer = new MutationObserver(() => {
      setResolved(resolvedTheme());
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });
    return () => observer.disconnect();
  }, []);

  const toggle = () => setThemeMode(resolved === "dark" ? "light" : "dark");

  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={toggle}
      aria-label={resolved === "dark" ? "Switch to light mode" : "Switch to dark mode"}
      className="cursor-pointer text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
      suppressHydrationWarning
    >
      {resolved === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
    </Button>
  );
}
