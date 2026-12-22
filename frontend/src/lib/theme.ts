import type { DeepPartial, Styles } from "klinecharts";

let scratchCanvas: HTMLCanvasElement | null = null;

/**
 * Resolves a CSS custom property (including oklch() tokens) into a Canvas 2D-safe
 * `rgba(r, g, b, a)` string by painting a 1x1 scratch pixel via browser color management.
 */
export function resolveCssColor(varName: string, alpha?: number): string {
  if (typeof window === "undefined") {
    return alpha !== undefined ? `rgba(128, 128, 128, ${alpha})` : "rgb(128, 128, 128)";
  }

  const raw = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  if (!raw) {
    return alpha !== undefined ? `rgba(128, 128, 128, ${alpha})` : "rgb(128, 128, 128)";
  }

  if (!scratchCanvas) {
    scratchCanvas = document.createElement("canvas");
    scratchCanvas.width = 1;
    scratchCanvas.height = 1;
  }
  const ctx = scratchCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return raw;

  ctx.clearRect(0, 0, 1, 1);
  ctx.fillStyle = "rgb(128, 128, 128)";
  ctx.fillStyle = raw;
  ctx.fillRect(0, 0, 1, 1);
  const [r, g, b, aByte] = ctx.getImageData(0, 0, 1, 1).data;
  const resolvedAlpha = alpha !== undefined ? alpha : Number((aByte / 255).toFixed(3));
  return resolvedAlpha >= 0.999
    ? `rgb(${r}, ${g}, ${b})`
    : `rgba(${r}, ${g}, ${b}, ${resolvedAlpha})`;
}

export function resolveChartFontFamily(): string {
  if (typeof window === "undefined") {
    return "ui-sans-serif, system-ui, sans-serif";
  }

  const allo = getComputedStyle(document.documentElement)
    .getPropertyValue("--font-allo-sans")
    .trim();
  if (allo) {
    return `${allo}, ui-sans-serif, system-ui, sans-serif`;
  }

  const bodyFont = getComputedStyle(document.body).fontFamily.trim();
  return bodyFont || "ui-sans-serif, system-ui, sans-serif";
}

export function resolveChartTheme(): DeepPartial<Styles> {
  const fontFamily = resolveChartFontFamily();
  const up = resolveCssColor("--positive");
  const upSoft = resolveCssColor("--positive", 0.3);
  const down = resolveCssColor("--negative");
  const downSoft = resolveCssColor("--negative", 0.3);
  const mutedFg = resolveCssColor("--muted-foreground");
  const fg = resolveCssColor("--foreground");
  const bg = resolveCssColor("--background");
  const popover = resolveCssColor("--popover");
  const border = resolveCssColor("--border");
  const gridColor = resolveCssColor("--foreground", 0.06);
  const crosshairLine = resolveCssColor("--muted-foreground", 0.45);
  const neutralBar = resolveCssColor("--muted-foreground", 0.7);
  const neutralBarSoft = resolveCssColor("--muted-foreground", 0.25);

  return {
    grid: {
      show: true,
      horizontal: {
        show: true,
        size: 1,
        color: gridColor,
        style: "dashed",
        dashedValue: [3, 3],
      },
      vertical: {
        show: true,
        size: 1,
        color: gridColor,
        style: "dashed",
        dashedValue: [3, 3],
      },
    },
    candle: {
      type: "candle_solid",
      bar: {
        upColor: up,
        downColor: down,
        noChangeColor: neutralBar,
        upBorderColor: up,
        downBorderColor: down,
        noChangeBorderColor: neutralBar,
        upWickColor: up,
        downWickColor: down,
        noChangeWickColor: neutralBar,
      },
      priceMark: {
        show: true,
        high: { show: true, color: mutedFg, textSize: 10, textFamily: fontFamily, textWeight: "500" },
        low: { show: true, color: mutedFg, textSize: 10, textFamily: fontFamily, textWeight: "500" },
        last: {
          show: true,
          upColor: up,
          downColor: down,
          noChangeColor: neutralBar,
          line: { show: true, style: "dashed", dashedValue: [3, 3], size: 1 },
          text: {
            show: true,
            size: 11,
            family: fontFamily,
            weight: "600",
            paddingLeft: 5,
            paddingRight: 5,
            paddingTop: 2,
            paddingBottom: 2,
            color: bg,
          },
        },
      },
      tooltip: {
        showRule: "always",
        showType: "standard",
        title: {
          show: true,
          size: 12,
          family: fontFamily,
          weight: "600",
          color: fg,
        },
        legend: {
          size: 11,
          family: fontFamily,
          weight: "400",
          color: mutedFg,
        },
      },
    },
    indicator: {
      bars: [
        {
          style: "fill",
          borderStyle: "solid",
          borderSize: 1,
          borderDashedValue: [2, 2],
          upColor: upSoft,
          downColor: downSoft,
          noChangeColor: neutralBarSoft,
        },
      ],
      lastValueMark: {
        text: {
          family: fontFamily,
          size: 10,
          weight: "500",
        },
      },
      tooltip: {
        title: {
          show: true,
          size: 11,
          family: fontFamily,
          weight: "500",
          color: mutedFg,
        },
        legend: {
          size: 11,
          family: fontFamily,
          weight: "400",
          color: mutedFg,
        },
      },
    },
    xAxis: {
      axisLine: { show: true, color: border, size: 1 },
      tickLine: { show: true, size: 1, length: 3, color: border },
      tickText: { show: true, color: mutedFg, size: 10, family: fontFamily, weight: "400" },
    },
    yAxis: {
      axisLine: { show: true, color: border, size: 1 },
      tickLine: { show: true, size: 1, length: 3, color: border },
      tickText: { show: true, color: mutedFg, size: 10, family: fontFamily, weight: "400" },
    },
    separator: {
      size: 1,
      color: border,
      fill: true,
      activeBackgroundColor: resolveCssColor("--foreground", 0.15),
    },
    crosshair: {
      show: true,
      horizontal: {
        show: true,
        line: { show: true, style: "dashed", dashedValue: [4, 2], size: 1, color: crosshairLine },
        text: {
          show: true,
          size: 11,
          family: fontFamily,
          weight: "500",
          color: fg,
          backgroundColor: popover,
        },
      },
      vertical: {
        show: true,
        line: { show: true, style: "dashed", dashedValue: [4, 2], size: 1, color: crosshairLine },
        text: {
          show: true,
          size: 11,
          family: fontFamily,
          weight: "500",
          color: fg,
          backgroundColor: popover,
        },
      },
    },
    overlay: {
      text: {
        family: fontFamily,
      },
    },
  };
}

export interface TradeMarkerColors {
  buyColor: string;
  buyBg: string;
  buyText: string;
  sellColor: string;
  sellBg: string;
  sellText: string;
}

let cachedMarkerColors: TradeMarkerColors | null = null;

export function resolveTradeMarkerColors(): TradeMarkerColors {
  cachedMarkerColors = {
    buyColor: resolveCssColor("--positive"),
    buyBg: resolveCssColor("--positive", 0.92),
    buyText: resolveCssColor("--positive-foreground"),
    sellColor: resolveCssColor("--negative"),
    sellBg: resolveCssColor("--negative", 0.92),
    sellText: resolveCssColor("--negative-foreground"),
  };
  return cachedMarkerColors;
}

export function getCachedTradeMarkerColors(): TradeMarkerColors {
  return cachedMarkerColors ?? resolveTradeMarkerColors();
}
