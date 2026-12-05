import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Navbar } from "@/components/navbar";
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
  title: "DocIQ",
  description: "Chat with your organization's documents",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col bg-zinc-50 font-sans text-zinc-950 dark:bg-zinc-950 dark:text-zinc-50">
        <ToastProvider>
          <Navbar />
          {children}
          <RateLimitBanner />
          <CreditsExhaustedBanner />
        </ToastProvider>
      </body>
    </html>
  );
}
