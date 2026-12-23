import React, { useCallback, useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  Loader2,
  RefreshCw,
  ScanFace,
  Upload,
  Users,
} from 'lucide-react';
import { StatusPill } from '../components/StatusPill';
import { systemApi } from '../services/api';
import type {
  DetectionAnalysisSnapshot,
  FacesLatestResponse,
  ImageAnalysisResponse,
} from '../types/api';

export const DetectionResults: React.FC = () => {
  const [latest, setLatest] = useState<DetectionAnalysisSnapshot | null>(null);
  const [facesData, setFacesData] = useState<FacesLatestResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [imageLoading, setImageLoading] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);
  const [imageRes, setImageRes] = useState<ImageAnalysisResponse | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [detRes, faceRes] = await Promise.all([
        systemApi.getLatestDetections(),
        systemApi.getLatestFaces(),
      ]);
      setLatest(detRes);
      setFacesData(faceRes);
    } catch {
      // keep previous snapshot on transient disconnect
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 2000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const handleAnalyzeImage = async (file: File | null) => {
    if (!file) return;
    setImageError(null);
    setImageLoading(true);
    try {
      const res = await systemApi.analyzeSingleImage(file);
      setImageRes(res);
    } catch (err) {
      setImageError(
        err instanceof Error ? err.message : 'Failed to analyze uploaded image.'
      );
    } finally {
      setImageLoading(false);
    }
  };

  const activeDetections = imageRes
    ? imageRes.analysis.person_detections
    : latest?.person_detections ?? [];
  const activeCrops = imageRes
    ? imageRes.face_crops
    : facesData?.crops ?? [];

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
            Detection Results & Face Crops
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Inspect real person bounding boxes, tracked IDs, and original vs
            AI-enhanced face crops.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void refresh()}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 transition"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      {/* Single Image Test Tool */}
      <section className="ice-card rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Test Single Photo (Smoke + Person + Face AI)
            </h3>
            <p className="text-xs text-slate-500">
              Upload any photo to run the currently enabled AI pipeline on your
              GPU and inspect boxes and face crops.
            </p>
          </div>
          <label className="cursor-pointer inline-flex items-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-blue-700 transition">
            {imageLoading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing...
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" />
                Upload Photo to Analyze
              </>
            )}
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => void handleAnalyzeImage(e.target.files?.[0] ?? null)}
            />
          </label>
        </div>

        {imageError && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{imageError}</span>
          </div>
        )}

        {imageRes && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
            <div className="space-y-1.5">
              <p className="text-xs font-semibold text-slate-600">Original Photo</p>
              <img
                src={imageRes.original_data_url}
                alt="Original uploaded photo"
                className="w-full rounded-xl border border-slate-200 object-contain max-h-80 bg-slate-50"
              />
            </div>
            <div className="space-y-1.5">
              <p className="text-xs font-semibold text-blue-700">
                AI Enhanced & Annotated
              </p>
              <img
                src={imageRes.annotated_data_url}
                alt="Annotated AI enhanced photo"
                className="w-full rounded-xl border border-blue-200 object-contain max-h-80 bg-slate-50"
              />
            </div>
          </div>
        )}
      </section>

      {/* Tracking Counts */}
      <section className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="ice-card rounded-2xl p-4">
          <p className="text-xs text-slate-500">Current Visible People</p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {imageRes
              ? imageRes.analysis.current_people_count
              : latest?.tracking?.current_visible_people ?? 0}
          </p>
        </div>
        <div className="ice-card rounded-2xl p-4">
          <p className="text-xs text-slate-500">Unique Tracked People (Session)</p>
          <p className="mt-1 text-2xl font-bold text-blue-700">
            {latest?.tracking?.unique_tracked_people ?? 0}
          </p>
        </div>
        <div className="ice-card rounded-2xl p-4">
          <p className="text-xs text-slate-500">Detected Faces</p>
          <p className="mt-1 text-2xl font-bold text-slate-900">
            {imageRes
              ? imageRes.analysis.face_count
              : latest?.face_count ?? 0}
          </p>
        </div>
      </section>

      {/* Person Detections Table */}
      <section className="ice-card rounded-2xl p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Users className="h-5 w-5 text-blue-600" />
          <h3 className="text-base font-semibold text-slate-900">
            Detected People & Bounding Boxes
          </h3>
        </div>

        {loading && !latest ? (
          <p className="text-xs text-slate-500">Loading latest detection results...</p>
        ) : activeDetections.length === 0 ? (
          <div className="ice-panel rounded-xl p-5 text-center text-xs text-slate-600">
            No people currently detected. Start a live camera stream or upload a
            photo above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-4">Track ID</th>
                  <th className="py-2 pr-4">Label</th>
                  <th className="py-2 pr-4">Confidence</th>
                  <th className="py-2">Bounding Box [x1, y1, x2, y2]</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activeDetections.map((det, idx) => (
                  <tr key={`${det.track_id ?? 'raw'}-${idx}`}>
                    <td className="py-2.5 pr-4 font-semibold text-blue-700">
                      {det.track_id !== null ? `#${det.track_id}` : 'Untracked'}
                    </td>
                    <td className="py-2.5 pr-4">{det.label}</td>
                    <td className="py-2.5 pr-4 font-medium">
                      {(det.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 font-mono text-slate-600">
                      [{det.bbox.join(', ')}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Face Crops (Original vs Reconstructed) */}
      <section className="ice-card rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ScanFace className="h-5 w-5 text-blue-600" />
            <h3 className="text-base font-semibold text-slate-900">
              Face Detection & Enhancement Crops
            </h3>
          </div>
          <StatusPill
            label={
              facesData?.face_detection_enabled
                ? 'Face AI Enabled'
                : 'Face AI Off (Enable in Mode 3 / Settings)'
            }
            tone={facesData?.face_detection_enabled ? 'success' : 'neutral'}
          />
        </div>

        {activeCrops.length === 0 ? (
          <div className="ice-panel rounded-xl p-5 text-center text-xs text-slate-600">
            No enhanced face crops available yet. Switch to{' '}
            <strong>Mode 3 — Complete AI Analysis</strong> (or enable Face
            Detection & Enhancement in Settings) and test with a visible face.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {activeCrops.map((crop, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-slate-200 p-4 space-y-3 bg-slate-50/40"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-800">
                    Face #{idx + 1} ({(crop.confidence * 100).toFixed(0)}%)
                  </span>
                  <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-[11px] font-medium text-blue-700">
                    {crop.label}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <p className="text-[11px] text-slate-500">Original Crop</p>
                    <img
                      src={crop.original_data_url}
                      alt={`Original face ${idx + 1}`}
                      className="w-full rounded-lg border border-slate-200 object-contain max-h-40 bg-white"
                    />
                  </div>
                  <div className="space-y-1">
                    <p className="text-[11px] text-blue-700 font-medium">
                      Enhanced Output
                    </p>
                    <img
                      src={crop.enhanced_data_url}
                      alt={`Enhanced face ${idx + 1}`}
                      className="w-full rounded-lg border border-blue-200 object-contain max-h-40 bg-white"
                    />
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </motion.div>
  );
};
