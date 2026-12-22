import type { Metadata, Viewport } from "next";
import { Google_Sans_Code } from "next/font/google";
import localFont from "next/font/local";
import { ThemeProvider } from "@/components/ThemeProvider";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

const alloSans = localFont({
  src: "../assets/AlloVariable.woff2",
  variable: "--font-allo-sans",
  display: "swap",
  weight: "100 900",
});

const googleSansCode = Google_Sans_Code({
  variable: "--font-google-sans-code",
  subsets: ["latin"],
  display: "swap",
  adjustFontFallback: false,
});

export const metadata: Metadata = {
  title: "Trading Agents — AI Paper Trading Terminal",
  description:
    "Educational AI & ML crypto paper-trading workstation powered by local Qwen3-0.6B inference and Binance public market streams.",
};

export const viewport: Viewport = {
  colorScheme: "dark light",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${alloSans.variable} ${googleSansCode.variable} h-full antialiased`}
    >
      <body className="min-h-full bg-sidebar text-sidebar-foreground font-sans selection:bg-foreground selection:text-background">
        <ThemeProvider
          attribute="class"
          defaultTheme="dark"
          enableSystem
          disableTransitionOnChange
        >
          <TooltipProvider>{children}</TooltipProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
