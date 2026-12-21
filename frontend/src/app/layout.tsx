import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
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
  title: "Trading Agents — AI Paper Trading Terminal",
  description:
    "Educational AI & ML crypto paper-trading workstation powered by local Qwen3-0.6B inference and Binance public market streams.",
};

export const viewport: Viewport = {
  colorScheme: "dark",
  themeColor: "#0b0e14",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} dark h-full antialiased`}
    >
      <body className="min-h-full bg-[var(--bg-canvas)] text-[var(--text-primary)] font-sans selection:bg-amber-400/25 selection:text-amber-100">
        {children}
      </body>
    </html>
  );
}
