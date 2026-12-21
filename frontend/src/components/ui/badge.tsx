import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide tabular-nums",
  {
    variants: {
      variant: {
        neutral: "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border border-[var(--border-subtle)]",
        up: "bg-[var(--color-up-soft)] text-[var(--color-up)] border border-[#0ecb81]/25",
        down: "bg-[var(--color-down-soft)] text-[var(--color-down)] border border-[#f6465d]/25",
        accent: "bg-amber-400/15 text-amber-300 border border-amber-400/25",
        ai: "bg-sky-400/15 text-sky-300 border border-sky-400/25",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
