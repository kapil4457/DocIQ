"use client";

import { MessageSquare } from "lucide-react";

/** Client-side current year: the footer prerenders statically, so the year
 * is only computed on the client. suppressHydrationWarning absorbs the
 * (year-only) difference between the prerendered and hydrated markup. */
function FooterYear() {
  return (
    <span suppressHydrationWarning>
      {typeof window === "undefined" ? "" : new Date().getFullYear()}
    </span>
  );
}

function LinkedInIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className="size-4" aria-hidden="true">
      <path d="M20.45 20.45h-3.55v-5.57c0-1.33-.03-3.04-1.85-3.04-1.86 0-2.14 1.45-2.14 2.94v5.67H9.35V9h3.41v1.56h.05c.47-.9 1.63-1.85 3.36-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.12 2.06 2.06 0 0 1 0 4.12zM7.12 20.45H3.56V9h3.56v11.45z" />
    </svg>
  );
}

function GitHubIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className="size-4" aria-hidden="true">
      <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.55v-2.15c-3.2.7-3.87-1.36-3.87-1.36-.52-1.33-1.28-1.69-1.28-1.69-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.69 1.25 3.35.96.1-.75.4-1.25.72-1.54-2.55-.29-5.23-1.28-5.23-5.68 0-1.26.45-2.28 1.18-3.09-.12-.29-.51-1.46.11-3.04 0 0 .96-.31 3.16 1.18a11 11 0 0 1 5.76 0c2.2-1.49 3.16-1.18 3.16-1.18.62 1.58.23 2.75.11 3.04.74.81 1.18 1.83 1.18 3.09 0 4.41-2.69 5.38-5.25 5.67.41.35.77 1.05.77 2.12v3.14c0 .3.21.67.8.55A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z" />
    </svg>
  );
}

export function Footer() {
  return (
    <footer className="relative z-0 mt-auto border-t border-zinc-200/60 bg-white/60 dark:border-zinc-800/60 dark:bg-zinc-950/60 dark:bg-zinc-800 dark:border-zinc-700">
      <div className="mx-auto flex w-full max-w-6xl flex-col items-center justify-between gap-2 px-4 py-4 text-xs text-zinc-500 sm:flex-row0">
        <span className="flex items-center gap-1.5">
          <MessageSquare className="size-3.5 text-zinc-400" />
          DocuSama
        </span>
        <span>
          © <FooterYear /> Kapil Soni · All rights reserved
        </span>
        <span className="flex items-center gap-3">
          <span>
            Built by{" "}
            <span className="font-medium text-zinc-600 dark:text-zinc-400">
              Kapil Soni
            </span>
          </span>
          <a
            href="https://www.linkedin.com/in/kapil4457/"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Kapil Soni on LinkedIn"
            className="text-zinc-400 transition-colors hover:text-zinc-700 dark:hover:text-zinc-300"
          >
            <LinkedInIcon />
          </a>
          <a
            href="https://github.com/kapil4457/"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Kapil Soni on GitHub"
            className="text-zinc-400 transition-colors hover:text-zinc-700 dark:hover:text-zinc-300"
          >
            <GitHubIcon />
          </a>
        </span>
      </div>
    </footer>
  );
}
