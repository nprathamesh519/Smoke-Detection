import React, { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  Download,
  Film,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import { BeforeAfterSlider } from '../components/BeforeAfterSlider';
import { videoService } from '../services/videoService';
import type { ImageEnhanceResponse, SavedResultItem } from '../types/api';

function formatBytes(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const Results: React.FC<{
  results: SavedResultItem[];
  onRefresh: () => void;
}> = ({ results, onRefresh }) => {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedIdParam = searchParams.get('id');

  const selectedResult =
    results.find((r) => r.id === selectedIdParam) ?? results[0] ?? null;

  const [frameIdx, setFrameIdx] = useState(0);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imageLoading, setImageLoading] = useState(false);
  const [imageResult, setImageResult] = useState<ImageEnhanceResponse | null>(null);
  const [imageError, setImageError] = useState<string | null>(null);

  useEffect(() => {
    setFrameIdx(0);
  }, [selectedResult?.id]);

  const handleImageEnhance = async (file: File | null) => {
    if (!file) return;
    setImageFile(file);
    setImageError(null);
    setImageLoading(true);
    try {
      const resp = await videoService.enhanceSingleImage(file);
      setImageResult(resp);
    } catch (err) {
      setImageError(
        err instanceof Error ? err.message : 'Failed to enhance image.'
      );
    } finally {
      setImageLoading(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-8"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">
            Results & Comparison
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Review previously processed videos or test a single smoke-affected
            photo with an interactive before/after slider.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 transition"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Saved Results
        </button>
      </div>

      {/* Saved Video History Section */}
      {results.length === 0 ? (
        <section className="ice-panel rounded-3xl p-8 text-center space-y-2">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-white text-blue-600 shadow-xs">
            <Film className="h-6 w-6" />
          </div>
          <h3 className="text-base font-semibold text-slate-900">
            No processed videos yet.
          </h3>
          <p className="text-sm text-slate-600">
            Upload a video to start your first enhancement.
          </p>
        </section>
      ) : (
        <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="ice-card rounded-2xl p-4 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900 px-1">
              Saved Videos ({results.length})
            </h3>
            <div className="space-y-2 max-h-[520px] overflow-y-auto pr-1">
              {results.map((item) => {
                const active = selectedResult?.id === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSearchParams({ id: item.id })}
                    className={`w-full text-left rounded-xl border p-3 transition ${
                      active
                        ? 'border-blue-500 bg-blue-50/80'
                        : 'border-slate-200 bg-white hover:bg-slate-50'
                    }`}
                  >
                    <p className="text-sm font-semibold text-slate-900 truncate">
                      {item.filename}
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      {item.width && item.height ? `${item.width}×${item.height}` : 'Resolution N/A'} •{' '}
                      {item.frame_count ?? 0} frames •{' '}
                      {formatBytes(item.output_size_bytes)}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {selectedResult && (
            <div className="lg:col-span-2 ice-card rounded-2xl p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-lg font-semibold text-slate-900">
                    {selectedResult.filename}
                  </h3>
                  <p className="text-xs text-slate-500">
                    {typeof selectedResult.actual_processing_fps === 'number' &&
                    typeof selectedResult.avg_frame_delay_ms === 'number'
                      ? `Processed at ${selectedResult.actual_processing_fps.toFixed(2)} FPS (${selectedResult.avg_frame_delay_ms.toFixed(1)} ms/frame)`
                      : typeof selectedResult.actual_processing_fps === 'number'
                        ? `Processed at ${selectedResult.actual_processing_fps.toFixed(2)} FPS`
                        : typeof selectedResult.processing_seconds === 'number'
                          ? `Processed in ${selectedResult.processing_seconds.toFixed(2)}s`
                          : 'Processing metrics not recorded for this file'}
                  </p>
                </div>
                <a
                  href={videoService.getMediaUrl(selectedResult.id, 'download')}
                  download={`enhanced_${selectedResult.filename}`}
                  className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition"
                >
                  <Download className="h-4 w-4" />
                  Download Enhanced MP4
                </a>
              </div>

              <div className="space-y-3">
                <div className="flex items-center gap-3">
                  <span className="text-xs font-medium text-slate-600 whitespace-nowrap">
                    Frame {frameIdx + 1} / {Math.max(1, selectedResult.frame_count ?? 1)}
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, (selectedResult.frame_count ?? 1) - 1)}
                    value={frameIdx}
                    onChange={(e) => setFrameIdx(Number(e.target.value))}
                    className="w-full accent-blue-600 cursor-pointer"
                  />
                </div>

                <BeforeAfterSlider
                  originalSrc={videoService.getSyncedFrameUrl(
                    selectedResult.id,
                    frameIdx,
                    'original'
                  )}
                  enhancedSrc={videoService.getSyncedFrameUrl(
                    selectedResult.id,
                    frameIdx,
                    'improved'
                  )}
                />
              </div>
            </div>
          )}
        </section>
      )}

      {/* Quick Single-Image Comparison Tool */}
      <section className="ice-card rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-50 text-blue-600">
              <ImageIcon className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Quick Photo Comparison
              </h3>
              <p className="text-xs text-slate-500">
                Upload a JPG or PNG image to see instant AI smoke & haze
                reduction without saving to disk.
              </p>
            </div>
          </div>

          <label className="cursor-pointer inline-flex items-center gap-2 rounded-xl border border-blue-200 bg-blue-50 px-4 py-2 text-xs font-semibold text-blue-700 hover:bg-blue-100 transition">
            {imageLoading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Enhancing Photo...
              </>
            ) : (
              <>
                <ImageIcon className="h-4 w-4" />
                {imageFile ? 'Try Another Photo' : 'Upload Photo'}
              </>
            )}
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => void handleImageEnhance(e.target.files?.[0] ?? null)}
            />
          </label>
        </div>

        {imageError && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{imageError}</span>
          </div>
        )}

        {imageResult && (
          <div className="space-y-4">
            <div className="flex flex-wrap gap-3 text-xs text-slate-600">
              <span>
                <strong>Size:</strong> {imageResult.width}×{imageResult.height}
              </span>
              <span>•</span>
              <span>
                <strong>AI Time:</strong> {imageResult.inference_ms.toFixed(1)} ms
              </span>
              <span>•</span>
              <span>
                <strong>Total Time:</strong>{' '}
                {imageResult.total_latency_ms.toFixed(1)} ms
              </span>
            </div>
            <BeforeAfterSlider
              originalSrc={imageResult.original_data_url}
              enhancedSrc={imageResult.enhanced_data_url}
              alt={imageResult.filename}
            />
          </div>
        )}
      </section>
    </motion.div>
  );
};
