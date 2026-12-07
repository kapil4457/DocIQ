import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Navbar } from "@/components/navbar";
import { Footer } from "@/components/footer";
import { ToastProvider } from "@/components/ui/toast";
import { RateLimitBanner } from "@/components/ui/rate-limit-banner";
import { CreditsExhaustedBanner } from "@/components/ui/credits-banner";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "DocuSama",
  description: "Chat with your organization's documents",
};

// Applied before hydration: reads the stored preference (light | dark | system)
// and sets the .dark class on <html> so the first paint is already themed —
// no flash of the wrong mode. Kept inline so it runs before first paint.
const themeInitScript = `
(function () {
  try {
    var stored = localStorage.getItem("docusama-theme");
    var mode = stored === "light" || stored === "dark" ? stored : "system";
    var dark = mode === "dark" ||
      (mode === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
    if (dark) document.documentElement.classList.add("dark");
  } catch (_) {}
})();
`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="min-h-full flex flex-col bg-zinc-50 font-sans text-zinc-950 dark:bg-zinc-900 dark:text-zinc-50">
        <ToastProvider>
          <Navbar />
          {/* Content sits in its own stacking layer above the footer: dropdown
              menus positioned near the page bottom must never paint under it. */}
          <div className="relative z-10 flex-1">
            {children}
          </div>
          <RateLimitBanner />
          <CreditsExhaustedBanner />
          <Footer />
        </ToastProvider>
      </body>
    </html>
  );
}
