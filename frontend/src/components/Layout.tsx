import React, { useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import {
  BarChart3,
  Bell,
  Camera,
  Eye,
  Film,
  HelpCircle,
  LayoutDashboard,
  Menu,
  ScanSearch,
  Settings as SettingsIcon,
  SlidersHorizontal,
  Smartphone,
  X,
} from 'lucide-react';
import { StatusPill, type PillTone } from './StatusPill';
import type { BackendLifecycleState } from '../types/api';

interface LayoutProps {
  children: React.ReactNode;
  serverConnected: boolean | null;
  lifecycleState: BackendLifecycleState;
  startupMessage: string;
  retrying: boolean;
  onRetryConnection: () => void;
  modelReady: boolean;
  gpuReady: boolean;
}

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/improve-video', label: 'Improve a Video', icon: Film },
  { to: '/live-camera', label: 'Live Camera', icon: Camera },
  { to: '/mobile-camera', label: 'Mobile Camera', icon: Smartphone },
  { to: '/detections', label: 'Detection Results', icon: ScanSearch },
  { to: '/alerts', label: 'Alerts', icon: Bell },
  { to: '/results', label: 'Results & Comparison', icon: SlidersHorizontal },
  { to: '/performance', label: 'Model Performance', icon: BarChart3 },
  { to: '/settings', label: 'Settings', icon: SettingsIcon },
  { to: '/help', label: 'Help & Guide', icon: HelpCircle },
];

export const Layout: React.FC<LayoutProps> = ({
  children,
  serverConnected,
  lifecycleState,
  startupMessage,
  retrying,
  onRetryConnection,
  modelReady,
  gpuReady,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const navigate = useNavigate();

  const LIFECYCLE_UI: Record<BackendLifecycleState, { label: string; tone: PillTone }> = {
    BACKEND_STARTING: { label: 'Backend Starting...', tone: 'info' },
    BACKEND_READY: { label: 'Backend Ready', tone: 'info' },
    AI_MODELS_LOADING: { label: 'AI Models Loading...', tone: 'info' },
    AI_MODELS_READY: { label: 'AI Models Ready', tone: 'success' },
    AI_MODEL_ERROR: { label: 'AI Model Error', tone: 'error' },
    BACKEND_ERROR: { label: 'Backend Error', tone: 'error' },
    BACKEND_OFFLINE: { label: 'Backend Offline', tone: 'error' },
  };
  const { label: connectionLabel, tone: connectionTone } = LIFECYCLE_UI[lifecycleState];

  const navContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <div className="flex items-center gap-3 px-2 py-3 mb-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm">
            <Eye className="h-5 w-5" />
          </div>
          <div>
            <p className="text-base font-bold tracking-tight text-slate-900">
              SmokeVision AI
            </p>
            <p className="text-[11px] font-medium text-blue-700">
              See More Clearly
            </p>
          </div>
        </div>

        <nav className="space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                  isActive
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-700 hover:bg-blue-50 hover:text-blue-700'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </div>

      <div className="ice-panel rounded-2xl p-4 space-y-2.5 text-xs">
        <p className="font-semibold text-slate-900">System Quick Status</p>
        <div className="flex items-center justify-between text-slate-600">
          <span>AI Model</span>
          <span className={modelReady ? 'font-semibold text-emerald-700' : 'text-amber-700'}>
            {modelReady ? 'Ready' : 'Checking'}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-600">
          <span>Graphics Card</span>
          <span className={gpuReady ? 'font-semibold text-emerald-700' : 'text-slate-600'}>
            {gpuReady ? 'GPU Ready' : 'CPU Mode'}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-600">
          <span>Storage</span>
          <span className="font-semibold text-blue-700">Local SSD</span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#f8fbff]">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-68 shrink-0 border-r border-slate-200/80 bg-white">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/35 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] bg-white shadow-xl">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute top-4 right-4 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
              aria-label="Close navigation menu"
            >
              <X className="h-5 w-5" />
            </button>
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
          <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8 py-3.5">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="lg:hidden rounded-xl border border-slate-200 p-2 text-slate-700 hover:bg-slate-50"
                aria-label="Open navigation menu"
              >
                <Menu className="h-5 w-5" />
              </button>
              <div className="truncate">
                <h1 className="text-sm sm:text-base font-semibold text-slate-900 truncate">
                  See More Clearly. Understand Smoke-Affected Scenes.
                </h1>
                <p className="hidden sm:block text-xs text-slate-500">
                  Local AI video and camera visibility enhancement powered by SmokeNet-Lite
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              <StatusPill label={connectionLabel} tone={connectionTone} />
              <button
                type="button"
                onClick={() => navigate('/help')}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-blue-50 hover:text-blue-700 transition"
              >
                <HelpCircle className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Help</span>
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 mx-auto w-full max-w-7xl px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
          {serverConnected === false && (
            <div className="mb-6 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900 flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="font-semibold">Backend Offline — Auto-retrying in background</p>
                <p className="text-xs text-amber-800">
                  {startupMessage} Start the backend with <code>start_smokevision.bat</code> or check Settings; this page connects automatically once ready.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={retrying}
                  onClick={onRetryConnection}
                  className="rounded-xl bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:bg-slate-400 transition"
                >
                  {retrying ? 'Retrying...' : 'Retry Connection'}
                </button>
                <button
                  type="button"
                  onClick={() => navigate('/settings')}
                  className="rounded-xl border border-amber-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-amber-900 hover:bg-amber-100 transition"
                >
                  Settings
                </button>
              </div>
            </div>
          )}
          {children}
        </main>
      </div>
    </div>
  );
};
