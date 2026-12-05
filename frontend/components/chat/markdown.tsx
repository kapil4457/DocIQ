"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { cn } from "@/lib/utils";

/**
 * Markdown renderer for assistant answers: lists, tables, emphasis.
 * Styled to match the app's zinc palette in both light and dark mode.
 * Wrapped in a fixed max-width so tables inside narrow bubbles can scroll
 * instead of overflowing.
 */
export function Markdown({ children, className = "" }: { children: string; className?: string }) {
  return (
    <div className={cn("min-w-0", className)}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p className="my-1.5 first:mt-0 last:mb-0">{children}</p>,
          ul: ({ children }) => (
            <ul className="my-1.5 list-disc space-y-1 pl-5 first:mt-0 last:mb-0">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="my-1.5 list-decimal space-y-1 pl-5 first:mt-0 last:mb-0">{children}</ol>
          ),
          li: ({ children }) => <li className="pl-0.5">{children}</li>,
          strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
          h1: ({ children }) => (
            <h1 className="mb-1.5 mt-2 text-base font-semibold first:mt-0">{children}</h1>
          ),
          h2: ({ children }) => (
            <h2 className="mb-1.5 mt-2 text-sm font-semibold first:mt-0">{children}</h2>
          ),
          h3: ({ children }) => (
            <h3 className="mb-1 mt-1.5 text-sm font-semibold first:mt-0">{children}</h3>
          ),
          table: ({ children }) => (
            <div className="my-2 overflow-x-auto rounded-lg border border-zinc-200 dark:border-zinc-700">
              <table className="w-full border-collapse text-xs">{children}</table>
            </div>
          ),
          thead: ({ children }) => (
            <thead className="bg-zinc-100 dark:bg-zinc-800">{children}</thead>
          ),
          th: ({ children }) => (
            <th className="border-b border-zinc-200 px-2.5 py-1.5 text-left font-semibold dark:border-zinc-700">
              {children}
            </th>
          ),
          td: ({ children }) => (
            <td className="border-b border-zinc-100 px-2.5 py-1.5 align-top last:border-b-0 dark:border-zinc-800/70">
              {children}
            </td>
          ),
          tr: ({ children }) => <tr>{children}</tr>,
          blockquote: ({ children }) => (
            <blockquote className="my-1.5 border-l-2 border-zinc-300 pl-3 text-zinc-600 dark:border-zinc-600 dark:text-zinc-400">
              {children}
            </blockquote>
          ),
          code: ({ children }) => (
            <code className="rounded bg-zinc-100 px-1 py-0.5 text-[0.85em] dark:bg-zinc-800">
              {children}
            </code>
          ),
          pre: ({ children }) => (
            <pre className="my-1.5 overflow-x-auto rounded-lg bg-zinc-900 p-3 text-xs text-zinc-100 dark:bg-zinc-800 first:mt-0 last:mb-0">
              {children}
            </pre>
          ),
          a: ({ children, href }) => (
            <a href={href} target="_blank" rel="noopener noreferrer"
               className="text-blue-600 underline underline-offset-2 dark:text-blue-400">
              {children}
            </a>
          ),
          hr: () => <hr className="my-2 border-zinc-200 dark:border-zinc-700" />,
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
