import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { AlertTriangle, BarChart3, CheckCircle2, Info, Loader2 } from 'lucide-react';
import { buildApiUrl, systemApi } from '../services/api';
import type {
  DatasetEvalBlock,
  EvaluationMetricStats,
  EvaluationSummaryResponse,
} from '../types/api';

function extractMean(
  val: EvaluationMetricStats | number | undefined
): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (val && typeof val === 'object' && typeof val.mean === 'number') {
    return val.mean;
  }
  return null;
}

const DATASET_LABELS: Record<string, { title: string; subtitle: string }> = {
  reside_validation: {
    title: 'Indoor Haze Benchmark (RESIDE ITS)',
    subtitle: '1,400 validation pairs testing standard haze removal',
  },
  hcgan_validation: {
    title: 'Heavy Haze Benchmark (HCGAN)',
    subtitle: '44 validation pairs testing denser haze scenes',
  },
  fo_haze_test: {
    title: 'Final Unseen Smoke & Haze Test (Fo-Haze)',
    subtitle: '200 completely unseen paired test scenes',
  },
};

export const ModelPerformance: React.FC = () => {
  const [data, setData] = useState<EvaluationSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await systemApi.getEvaluationSummary();
        if (active) setData(res);
      } catch (err) {
        if (active) {
          setErrorMsg(
            err instanceof Error
              ? err.message
              : 'Could not load saved evaluation reports.'
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, []);

  const summaryEntries = data?.validation_summary
    ? Object.entries(data.validation_summary).filter(([, block]) => {
        if (!block || typeof block !== 'object') return false;
        const b = block as DatasetEvalBlock;
        return (
          extractMean(b.original_psnr) !== null ||
          extractMean(b.enhanced_psnr) !== null
        );
      })
    : [];

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-6"
    >
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Model Performance</h2>
        <p className="mt-1 text-sm text-slate-600">
          Measured clarity, structure preservation, and speed results from our
          actual trained SmokeNet-Lite evaluation reports.
        </p>
      </div>

      {/* Honest limitation disclaimer */}
      <div className="rounded-2xl border border-blue-200 bg-blue-50/80 px-5 py-4 text-sm text-slate-800 flex items-start gap-3">
        <Info className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <p className="font-semibold text-slate-900">
            Realistic Expectation on Real Smoke
          </p>
          <p className="text-xs text-slate-700 mt-1 leading-relaxed">
            SmokeNet-Lite noticeably improves light haze and thin smoke scenes.
            However, completely thick or opaque real-world smoke blocks light
            physically and cannot be reconstructed with 100% certainty.
          </p>
        </div>
      </div>

      {loading ? (
        <div className="ice-card rounded-2xl p-10 flex items-center justify-center gap-3 text-sm text-slate-600">
          <Loader2 className="h-5 w-5 animate-spin text-blue-600" />
          Loading verified evaluation results...
        </div>
      ) : errorMsg ? (
        <div className="rounded-2xl border border-amber-200 bg-amber-50 p-5 text-sm text-amber-900 flex items-center gap-3">
          <AlertTriangle className="h-5 w-5 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      ) : !data?.available || summaryEntries.length === 0 ? (
        <div className="ice-panel rounded-2xl p-8 text-center text-sm text-slate-700">
          Evaluation summary reports are currently <strong>Not Available</strong>{' '}
          from the server.
        </div>
      ) : (
        <div className="space-y-6">
          {/* Plain-English Metrics Explanation */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="ice-panel rounded-2xl p-4">
              <p className="text-xs font-semibold text-blue-900">
                Visual Clarity Score (PSNR)
              </p>
              <p className="mt-1 text-xs text-slate-700">
                Measured in decibels (dB). Higher scores mean cleaner colors and
                sharper image details compared to a smoke-free photo.
              </p>
            </div>
            <div className="ice-panel rounded-2xl p-4">
              <p className="text-xs font-semibold text-blue-900">
                Structure Preservation Score (SSIM)
              </p>
              <p className="mt-1 text-xs text-slate-700">
                Ranges from 0% to 100%. Closer to 100% means edges, objects, and
                scene shapes stayed faithful without distortion.
              </p>
            </div>
          </div>

          {/* Dataset Benchmark Cards with Visual Comparison Bars */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {summaryEntries.map(([key, rawBlock]) => {
              const block = rawBlock as DatasetEvalBlock;
              const origPsnr = extractMean(block.original_psnr);
              const enhPsnr = extractMean(block.enhanced_psnr);
              const origSsim = extractMean(block.original_ssim);
              const enhSsim = extractMean(block.enhanced_ssim);
              const meta = DATASET_LABELS[key] ?? {
                title: key.replace(/_/g, ' '),
                subtitle: 'Verified evaluation dataset',
              };

              return (
                <div key={key} className="ice-card rounded-2xl p-6 space-y-5">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h3 className="text-base font-semibold text-slate-900">
                        {meta.title}
                      </h3>
                      <p className="text-xs text-slate-500">{meta.subtitle}</p>
                    </div>
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-700">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Measured
                    </span>
                  </div>

                  {/* Visual Clarity Bar Chart */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700">
                        Visual Clarity (PSNR dB)
                      </span>
                      <span className="font-semibold text-blue-700">
                        {origPsnr !== null ? origPsnr.toFixed(2) : 'N/A'} →{' '}
                        {enhPsnr !== null ? enhPsnr.toFixed(2) : 'N/A'} dB
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2 text-[11px] text-slate-500">
                        <span className="w-16">Before</span>
                        <div className="flex-1 h-2.5 rounded-full bg-slate-100 overflow-hidden">
                          <div
                            className="h-full bg-slate-400 rounded-full"
                            style={{
                              width: `${Math.min(100, ((origPsnr ?? 0) / 35) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                      <div className="flex items-center gap-2 text-[11px] text-blue-700 font-medium">
                        <span className="w-16">After AI</span>
                        <div className="flex-1 h-2.5 rounded-full bg-blue-50 overflow-hidden">
                          <div
                            className="h-full bg-blue-600 rounded-full"
                            style={{
                              width: `${Math.min(100, ((enhPsnr ?? 0) / 35) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Structure Similarity Bar Chart */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700">
                        Structure Accuracy (SSIM)
                      </span>
                      <span className="font-semibold text-emerald-700">
                        {origSsim !== null
                          ? `${(origSsim * 100).toFixed(1)}%`
                          : 'N/A'}{' '}
                        →{' '}
                        {enhSsim !== null
                          ? `${(enhSsim * 100).toFixed(1)}%`
                          : 'N/A'}
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2 text-[11px] text-slate-500">
                        <span className="w-16">Before</span>
                        <div className="flex-1 h-2.5 rounded-full bg-slate-100 overflow-hidden">
                          <div
                            className="h-full bg-slate-400 rounded-full"
                            style={{
                              width: `${Math.min(100, (origSsim ?? 0) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                      <div className="flex items-center gap-2 text-[11px] text-emerald-700 font-medium">
                        <span className="w-16">After AI</span>
                        <div className="flex-1 h-2.5 rounded-full bg-emerald-50 overflow-hidden">
                          <div
                            className="h-full bg-emerald-500 rounded-full"
                            style={{
                              width: `${Math.min(100, (enhSsim ?? 0) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Saved Sample Visual Comparisons */}
          {data.comparison_images.length > 0 && (
            <section className="ice-card rounded-2xl p-6 space-y-4">
              <div className="flex items-center gap-2">
                <BarChart3 className="h-5 w-5 text-blue-600" />
                <h3 className="text-base font-semibold text-slate-900">
                  Saved Evaluation Visual Grids
                </h3>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {data.comparison_images.slice(0, 6).map((img) => (
                  <div
                    key={img.name}
                    className="rounded-xl border border-slate-200 p-3 space-y-2 bg-slate-50/40"
                  >
                    <p className="text-xs font-medium text-slate-700 truncate">
                      {img.name}
                    </p>
                    <img
                      src={buildApiUrl(img.url)}
                      alt={img.name}
                      loading="lazy"
                      className="w-full rounded-lg border border-slate-200 object-contain bg-white"
                    />
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </motion.div>
  );
};
