"use client";

import { memo, useState } from "react";
import Image from "next/image";
import { cn } from "@/lib/utils";

const BINANCE_LOGO_BASE_URL = "https://bin.bnbstatic.com/static/assets/logos";

interface CryptoIconProps {
  /** Full trading pair (e.g. "BTCUSDT") or base asset (e.g. "BTC") */
  symbol: string;
  className?: string;
}

function extractBase(symbol: string): string {
  const upper = symbol.trim().toUpperCase();
  return upper.replace(/(USDT|USDC|BUSD|FDUSD|USD)$/, "") || upper;
}

/**
 * Displays official crypto asset logos directly from Binance's public static CDN,
 * falling back to a minimal monochrome initials badge if offline or unavailable.
 */
export const CryptoIcon = memo(function CryptoIcon({
  symbol,
  className,
}: CryptoIconProps) {
  const base = extractBase(symbol);
  const [failedBase, setFailedBase] = useState<string | null>(null);
  const sizeClass = className ?? "size-5";

  if (failedBase === base) {
    return (
      <span
        aria-hidden="true"
        className={cn(
          "inline-flex shrink-0 items-center justify-center rounded-full bg-muted font-mono text-[9px] font-semibold text-foreground select-none",
          sizeClass,
        )}
      >
        {base.slice(0, 2)}
      </span>
    );
  }

  return (
    <Image
      src={`${BINANCE_LOGO_BASE_URL}/${encodeURIComponent(base)}.png`}
      alt=""
      aria-hidden="true"
      width={24}
      height={24}
      unoptimized
      draggable={false}
      referrerPolicy="no-referrer"
      onError={() => setFailedBase(base)}
      className={cn("inline-block shrink-0 rounded-full object-cover select-none", sizeClass)}
    />
  );
});
