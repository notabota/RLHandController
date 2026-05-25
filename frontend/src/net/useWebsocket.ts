import { useEffect, useRef } from "react";
import { useDemoStore } from "@/state/store";

export function useWebsocket(url = "ws://localhost:8765") {
  const wsRef = useRef<WebSocket | null>(null);
  const ingest = useDemoStore((s) => s.ingest);
  const setConnected = useDemoStore((s) => s.setConnected);
  const setSender = useDemoStore((s) => s.setSender);

  useEffect(() => {
    let stopped = false;
    let retryDelay = 500;

    const connect = () => {
      const ws = new WebSocket(url);
      wsRef.current = ws;

      ws.onopen = () => {
        setConnected(true);
        retryDelay = 500;
        setSender((msg) => ws.send(JSON.stringify(msg)));
      };
      ws.onclose = () => {
        setConnected(false);
        if (stopped) return;
        setTimeout(connect, retryDelay);
        retryDelay = Math.min(retryDelay * 1.5, 5000);
      };
      ws.onerror = () => ws.close();
      ws.onmessage = (e) => {
        try {
          const payload = JSON.parse(e.data);
          ingest(payload);
        } catch {
          // ignore malformed
        }
      };
    };

    connect();
    return () => {
      stopped = true;
      wsRef.current?.close();
    };
  }, [url, ingest, setConnected, setSender]);
}
