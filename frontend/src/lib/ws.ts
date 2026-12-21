import type { WSEventEnvelope } from "./types";

export type WSConnectionState = "connecting" | "connected" | "reconnecting" | "disconnected";

interface TradingWSClientOptions {
  symbol: string;
  interval: string;
  onEvent: (event: WSEventEnvelope) => void;
  onStatusChange: (status: WSConnectionState) => void;
}

const WS_BASE =
  process.env.NEXT_PUBLIC_WS_URL?.replace(/\/$/, "") || "ws://127.0.0.1:8000/ws/stream";

export class TradingWSClient {
  private ws: WebSocket | null = null;
  private symbol: string;
  private interval: string;
  private onEvent: (event: WSEventEnvelope) => void;
  private onStatusChange: (status: WSConnectionState) => void;
  private closedManually = false;
  private reconnectAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;

  constructor(options: TradingWSClientOptions) {
    this.symbol = options.symbol.toUpperCase();
    this.interval = options.interval;
    this.onEvent = options.onEvent;
    this.onStatusChange = options.onStatusChange;
  }

  connect(): void {
    if (typeof window === "undefined") return;
    this.closedManually = false;
    this.openSocket();
  }

  subscribe(symbol: string, interval: string): void {
    const cleanSymbol = symbol.toUpperCase();
    const changed = cleanSymbol !== this.symbol || interval !== this.interval;
    this.symbol = cleanSymbol;
    this.interval = interval;

    if (!changed) return;
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: "subscribe",
          symbol: this.symbol,
          interval: this.interval,
        }),
      );
    }
  }

  disconnect(): void {
    this.closedManually = true;
    this.clearTimers();
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onmessage = null;
      this.ws.onerror = null;
      this.ws.onclose = null;
      this.ws.close(1000, "client_disconnect");
      this.ws = null;
    }
    this.onStatusChange("disconnected");
  }

  private openSocket(): void {
    this.clearTimers();
    this.onStatusChange(this.reconnectAttempts === 0 ? "connecting" : "reconnecting");

    const url = `${WS_BASE}?symbol=${encodeURIComponent(this.symbol)}&interval=${encodeURIComponent(this.interval)}`;
    const socket = new WebSocket(url);
    this.ws = socket;

    socket.onopen = () => {
      this.reconnectAttempts = 0;
      this.onStatusChange("connected");
      this.heartbeatTimer = setInterval(() => {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({ type: "ping" }));
        }
      }, 20_000);
    };

    socket.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(String(evt.data)) as WSEventEnvelope;
        if (parsed && typeof parsed.type === "string") {
          this.onEvent(parsed);
        }
      } catch {
        // Ignore malformed frames safely
      }
    };

    socket.onerror = () => {
      // onclose will trigger backoff reconnect
    };

    socket.onclose = () => {
      this.clearTimers();
      this.ws = null;
      if (this.closedManually) {
        this.onStatusChange("disconnected");
        return;
      }
      this.scheduleReconnect();
    };
  }

  private scheduleReconnect(): void {
    this.onStatusChange("reconnecting");
    const delayMs = Math.min(10_000, 600 * 2 ** Math.min(this.reconnectAttempts, 5));
    this.reconnectAttempts += 1;
    this.reconnectTimer = setTimeout(() => {
      if (!this.closedManually) {
        this.openSocket();
      }
    }, delayMs);
  }

  private clearTimers(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }
}
