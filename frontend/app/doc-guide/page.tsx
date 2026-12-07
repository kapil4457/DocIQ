import Link from "next/link";
import { FileText, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";

const FILE_TYPES: {
  ext: string;
  label: string;
  limits: string[];
  tips: string[];
}[] = [
  {
    ext: "PDF",
    label: "Documents & manuals",
    limits: ["Up to 1,000 pages"],
    tips: ["Text-based PDFs give the best search results."],
  },
  {
    ext: "DOCX",
    label: "Word documents",
    limits: ["No extra limits beyond file size"],
    tips: ["Use standard heading styles so sections stay organized."],
  },
  {
    ext: "XLSX",
    label: "Spreadsheets",
    limits: ["Up to 500 sheets", "Up to 100,000 rows per sheet"],
    tips: ["Keep one topic per sheet; give each sheet a clear name."],
  },
  {
    ext: "PPTX",
    label: "Presentations",
    limits: ["Up to 500 slides"],
    tips: ["Keep key facts as text, not only inside images."],
  },
  {
    ext: "TXT / MD",
    label: "Plain text & Markdown",
    limits: ["Up to 1,000,000 lines", "Lines up to 100,000 characters"],
    tips: ["Markdown headings improve section-level answers."],
  },
  {
    ext: "CSV",
    label: "Tabular data",
    limits: [
      "Up to 1,000,000 rows",
      "Up to 10,000 columns",
      "Single cell up to 1 MB",
    ],
    tips: ["Include a clear header row — column names become searchable."],
  },
  {
    ext: "HTML",
    label: "Web pages",
    limits: ["No extra limits beyond file size"],
    tips: ["Save the complete page with its content, not just a link."],
  },
  {
    ext: "PNG",
    label: "Images / screenshots",
    limits: ["Up to 30,000 × 30,000 pixels"],
    tips: ["Readable text in the image gives better answers."],
  },
];

export default function DocGuidePage() {
  return (
    <main className="mx-auto w-full max-w-4xl px-4 py-10">
      <div className="mb-8">
        <h1 className="flex items-center gap-2.5 text-2xl font-semibold tracking-tight text-zinc-950 dark:text-zinc-50">
          <FileText className="size-6 text-zinc-400" />
          Doc Guide
        </h1>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
          Accepted file types and their limits. Keep this page as your quick
          reference before uploading.
        </p>
      </div>

      <section className="mb-8 rounded-xl border border-zinc-200/80 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700">
        <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          <Upload className="size-4" />
          All file types
        </h2>
        <ul className="space-y-1.5 text-sm text-zinc-700 dark:text-zinc-300">
          <li className="flex gap-2">
            <span className="mt-2 size-1 shrink-0 rounded-full bg-zinc-400 dark:bg-zinc-600" />
            <span>
              <strong className="text-zinc-950 dark:text-zinc-50">Accepted types:</strong>{" "}
              PDF, DOCX, XLSX, PPTX, TXT, MD, PNG, HTML, CSV.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 size-1 shrink-0 rounded-full bg-zinc-400 dark:bg-zinc-600" />
            <span>
              <strong className="text-zinc-950 dark:text-zinc-50">Size limit:</strong>{" "}
              50 MB per file.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 size-1 shrink-0 rounded-full bg-zinc-400 dark:bg-zinc-600" />
            <span>
              <strong className="text-zinc-950 dark:text-zinc-50">Content:</strong>{" "}
              documents must contain readable text — an empty or purely
              graphical file without readable text cannot be indexed.
            </span>
          </li>
          <li className="flex gap-2">
            <span className="mt-2 size-1 shrink-0 rounded-full bg-zinc-400 dark:bg-zinc-600" />
            <span>
              <strong className="text-zinc-950 dark:text-zinc-50">Versioning:</strong>{" "}
              a new upload can be added as a new version of an existing document
              of the same type.
            </span>
          </li>
        </ul>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Per file type
        </h2>
        <div className="grid gap-3 sm:grid-cols-2">
          {FILE_TYPES.map((t) => (
            <div
              key={t.ext}
              className="hover-lift rounded-xl border border-zinc-200/80 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-800 dark:border-zinc-700"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="rounded-md bg-zinc-950 px-2 py-0.5 text-[11px] font-semibold tracking-wide text-zinc-50 dark:bg-zinc-100 dark:text-zinc-950">
                  {t.ext}
                </span>
                <span className="text-xs text-zinc-400">{t.label}</span>
              </div>
              <ul className="mt-2.5 space-y-1 text-xs text-zinc-700 dark:text-zinc-300">
                {t.limits.map((l) => (
                  <li key={l} className="flex gap-1.5">
                    <span className="mt-1.5 size-1 shrink-0 rounded-full bg-zinc-400 dark:bg-zinc-600" />
                    {l}
                  </li>
                ))}
              </ul>
              <p className="mt-2 text-xs leading-relaxed text-zinc-5000">
                <span className="font-medium text-zinc-600 dark:text-zinc-400">Tip:</span>{" "}
                {t.tips[0]}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section className="mt-8 flex flex-col items-start gap-2 rounded-xl border border-zinc-200/80 bg-zinc-50 p-5 sm:flex-row sm:items-center sm:justify-between dark:border-zinc-800/40 dark:bg-zinc-800/50 dark:border-zinc-700">
        <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
          Every file is scanned for malware and screened automatically before
          processing. Documents that do not pass the checks are not made
          available.
        </p>
        <Link href="/chat">
          <Button size="sm" className="cursor-pointer shrink-0">
            Ask a question
          </Button>
        </Link>
      </section>
    </main>
  );
}
