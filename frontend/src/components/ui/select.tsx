"use client";

import * as React from "react";
import { Select as BaseSelect } from "@base-ui/react/select";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

export interface SelectOption {
  value: string;
  label: string;
  sublabel?: string;
}

export interface SelectProps {
  value: string;
  onValueChange: (value: string) => void;
  options: SelectOption[];
  placeholder?: string;
  disabled?: boolean;
  className?: string;
  "aria-label"?: string;
}

export function Select({
  value,
  onValueChange,
  options,
  placeholder = "Select…",
  disabled,
  className,
  "aria-label": ariaLabel,
}: SelectProps) {
  const selected = options.find((opt) => opt.value === value);

  return (
    <BaseSelect.Root
      value={value}
      onValueChange={(next) => {
        if (next !== null) onValueChange(String(next));
      }}
      disabled={disabled}
    >
      <BaseSelect.Trigger
        aria-label={ariaLabel}
        className={cn(
          "flex h-8 w-full cursor-pointer items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 text-xs text-[var(--text-primary)] transition-colors hover:border-[var(--border-strong)] focus-visible:border-amber-400/70 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50",
          className,
        )}
      >
        <span className="truncate">{selected?.label ?? placeholder}</span>
        <BaseSelect.Icon className="shrink-0 text-[var(--text-muted)]">
          <ChevronDown className="h-3.5 w-3.5" />
        </BaseSelect.Icon>
      </BaseSelect.Trigger>
      <BaseSelect.Portal>
        <BaseSelect.Positioner sideOffset={4} className="z-50">
          <BaseSelect.Popup className="min-w-[var(--anchor-width)] overflow-hidden rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-1 shadow-xl shadow-black/50">
            <BaseSelect.List className="max-h-60 overflow-y-auto cex-scroll">
              {options.map((opt) => (
                <BaseSelect.Item
                  key={opt.value}
                  value={opt.value}
                  className="flex cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 text-xs text-[var(--text-primary)] outline-none data-[highlighted]:bg-[#222c3f] data-[selected]:text-amber-300"
                >
                  <div className="min-w-0">
                    <BaseSelect.ItemText className="block truncate">
                      {opt.label}
                    </BaseSelect.ItemText>
                    {opt.sublabel ? (
                      <span className="block truncate text-[10px] text-[var(--text-muted)]">
                        {opt.sublabel}
                      </span>
                    ) : null}
                  </div>
                  <BaseSelect.ItemIndicator className="shrink-0 text-amber-400">
                    <Check className="h-3.5 w-3.5" />
                  </BaseSelect.ItemIndicator>
                </BaseSelect.Item>
              ))}
            </BaseSelect.List>
          </BaseSelect.Popup>
        </BaseSelect.Positioner>
      </BaseSelect.Portal>
    </BaseSelect.Root>
  );
}
