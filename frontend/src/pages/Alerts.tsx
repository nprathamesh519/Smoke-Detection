import React, { useCallback, useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Bell, BellOff, Trash2 } from 'lucide-react';
import { StatusPill } from '../components/StatusPill';
import { buildApiUrl, systemApi } from '../services/api';
import type { AlertEventItem } from '../types/api';

export const Alerts: React.FC = () => {
  const [enabled, setEnabled] = useState(true);
  const [alerts, setAlerts] = useState<AlertEventItem[]>([]);
  const [wsConnected, setWsConnected] = useState(false);

  const loadAlerts = useCallback(async () => {
    try {
      const res = await systemApi.getAlerts(50);
      setEnabled(res.enabled);
      setAlerts(res.alerts || []);
    } catch {
      // ignore transient error
    }
  }, []);

  useEffect(() => {
    void loadAlerts();
    const httpUrl = buildApiUrl('/api/alerts/ws');
    const wsUrl = httpUrl.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:');

    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(wsUrl);
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => setWsConnected(false);
      ws.onerror = () => setWsConnected(false);
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data) as {
            type?: string;
            enabled?: boolean;
            recent?: AlertEventItem[];
            event?: AlertEventItem;
          };
          if (typeof msg.enabled === 'boolean') {
            setEnabled(msg.enabled);
          }
          if (msg.type === 'status' && Array.isArray(msg.recent)) {
            setAlerts(msg.recent);
          } else if (msg.type === 'alert' && msg.event) {
            const incoming = msg.event;
            setAlerts((prev) => [incoming, ...prev].slice(0, 50));
          }
        } catch {
          // ignore malformed messages
        }
      };
    } catch {
      setWsConnected(false);
    }

    return () => {
      if (ws) ws.close();
    };
  }, [loadAlerts]);

  const handleToggle = async () => {
    const next = !enabled;
    try {
      await systemApi.updateDetectionConfig({ alerts_enabled: next });
      setEnabled(next);
    } catch {
      // ignore if unauthorized
    }
  };

  const handleClear = async () => {
    try {
      await systemApi.clearAlerts();
      setAlerts([]);
    } catch {
      // ignore if unauthorized
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">
            Real-Time Detection Alerts
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Live notifications triggered only when real people are detected in
            camera or analyzed frames.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <StatusPill
            label={wsConnected ? 'Live Feed Connected' : 'Polling / Reconnecting'}
            tone={wsConnected ? 'success' : 'neutral'}
          />
          <button
            type="button"
            onClick={() => void handleToggle()}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              enabled
                ? 'border-blue-300 bg-blue-50 text-blue-700'
                : 'border-slate-200 bg-white text-slate-600'
            }`}
          >
            {enabled ? <Bell className="h-3.5 w-3.5" /> : <BellOff className="h-3.5 w-3.5" />}
            Alerts: {enabled ? 'ON' : 'OFF'}
          </button>
          <button
            type="button"
            onClick={() => void handleClear()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 transition"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {alerts.length === 0 ? (
        <div className="ice-panel rounded-3xl p-10 text-center space-y-2">
          <Bell className="h-8 w-8 text-blue-600 mx-auto" />
          <p className="text-sm font-semibold text-slate-900">No alerts yet</p>
          <p className="text-xs text-slate-600">
            Alerts appear automatically when YOLOv8n detects a person in live
            video or uploaded analysis.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {alerts.map((alert) => (
            <div
              key={alert.alert_id}
              className="ice-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3"
            >
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <StatusPill
                    label={alert.severity === 'high' ? 'Attention' : 'Detected'}
                    tone={alert.severity === 'high' ? 'warning' : 'info'}
                  />
                  <span className="text-sm font-semibold text-slate-900">
                    {alert.message}
                  </span>
                </div>
                <p className="text-xs text-slate-500">
                  Visible count: {alert.visible_people_count} • Track IDs:{' '}
                  {alert.track_ids.length > 0
                    ? alert.track_ids.map((id) => `#${id}`).join(', ')
                    : 'N/A'}
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {new Date(alert.timestamp).toLocaleTimeString()}
              </span>
            </div>
          ))}
        </div>
      )}
    </motion.div>
  );
};
