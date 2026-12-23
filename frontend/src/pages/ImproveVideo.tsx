import React, { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  CheckCircle2,
  Download,
  Film,
  Loader2,
  StopCircle,
  Upload,
} from 'lucide-react';
import { BeforeAfterSlider } from '../components/BeforeAfterSlider';
import { ApiError } from '../services/api';
import { videoService } from '../services/videoService';
import type { VideoEnhancementJob } from '../types/api';

const ACCEPTED_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv'];

function formatSize(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatResolution(res: { width: number; height: number } | null): string {
  if (!res) return 'N/A';
  return `${res.width}×${res.height}`;
}

export const ImproveVideo: React.FC<{ onJobCompleted: () => void }> = ({
  onJobCompleted,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [qualityMode, setQualityMode] = useState<'Standard' | 'High'>('Standard');
  const [saveOutput, setSaveOutput] = useState(true);

  const [job, setJob] = useState<VideoEnhancementJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [frameIdx, setFrameIdx] = useState(0);
  const [compareMode, setCompareMode] = useState<'slider' | 'side' | 'video'>('slider');

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!job || (job.status !== 'queued' && job.status !== 'processing')) {
      return;
    }

    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const updated = await videoService.getJobStatus(job.job_id);
        if (cancelled) return;
        setJob(updated);
        if (updated.status === 'completed') {
          setFrameIdx(0);
          onJobCompleted();
        }
      } catch (err) {
        if (cancelled) return;
        setErrorMsg(
          err instanceof Error
            ? err.message
            : 'Lost connection while checking processing progress.'
        );
      }
    }, 800);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [job?.job_id, job?.status, onJobCompleted]);

  const handleFilePicked = (file: File | null) => {
    setErrorMsg(null);
    if (!file) return;
    const lower = file.name.toLowerCase();
    const valid = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!valid) {
      setErrorMsg(
        `Unsupported file format. Please choose ${ACCEPTED_EXTENSIONS.join(', ')}.`
      );
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setJob(null);
  };

  const handleStartEnhancement = async () => {
    if (!selectedFile) return;
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const created = await videoService.uploadVideoForEnhancement(
        selectedFile,
        qualityMode,
        saveOutput
      );
      setJob(created);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setErrorMsg(
          'Server security token is required in LAN mode. Open Settings and enter your API token.'
        );
      } else {
        setErrorMsg(
          err instanceof Error ? err.message : 'Failed to start video enhancement.'
        );
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    if (!job) return;
    try {
      const updated = await videoService.cancelJob(job.job_id);
      setJob(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not cancel job.');
    }
  };

  const isRunning =
    submitting || job?.status === 'queued' || job?.status === 'processing';
  const maxFrameIndex = Math.max(0, (job?.total_frames || 1) - 1);

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-6"
    >
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Improve a Video</h2>
        <p className="mt-1 text-sm text-slate-600">
          Upload a saved smoke or haze video to clean visibility frame by frame on
          your laptop GPU.
        </p>
      </div>

      {errorMsg && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 flex items-start gap-3">
          <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Upload & Options */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 ice-card rounded-2xl p-6 space-y-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const file = e.dataTransfer.files?.[0] ?? null;
              handleFilePicked(file);
            }}
            onClick={() => !isRunning && fileInputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition ${
              dragActive
                ? 'border-blue-500 bg-blue-50/80'
                : 'border-slate-300 bg-slate-50/50 hover:border-blue-400 hover:bg-blue-50/40'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.avi,.mov,.mkv,video/*"
              className="hidden"
              onChange={(e) => handleFilePicked(e.target.files?.[0] ?? null)}
            />
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-blue-100 text-blue-600">
              <Upload className="h-6 w-6" />
            </div>
            <p className="mt-3 text-sm font-semibold text-slate-900">
              {selectedFile
                ? selectedFile.name
                : 'Drag and drop a video here, or click to browse'}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Supported formats: MP4, AVI, MOV, MKV •{' '}
              {selectedFile
                ? `Selected size: ${formatSize(selectedFile.size)}`
                : 'Stays private on your laptop'}
            </p>
          </div>

          {previewUrl && (
            <div className="space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Original Video Preview
              </p>
              <video
                src={previewUrl}
                controls
                className="w-full max-h-72 rounded-2xl border border-slate-200 bg-slate-950/5"
              />
            </div>
          )}
        </div>

        {/* Settings Panel */}
        <div className="ice-card rounded-2xl p-6 space-y-5 flex flex-col justify-between">
          <div className="space-y-5">
            <h3 className="text-base font-semibold text-slate-900">
              Enhancement Options
            </h3>

            <div className="space-y-2">
              <label className="text-xs font-medium text-slate-700">
                Processing Quality Mode
              </label>
              <div className="grid grid-cols-2 gap-2">
                {(['Standard', 'High'] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    disabled={isRunning}
                    onClick={() => setQualityMode(mode)}
                    className={`rounded-xl border px-3 py-2.5 text-sm font-medium transition ${
                      qualityMode === mode
                        ? 'border-blue-600 bg-blue-600 text-white'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {mode}
                  </button>
                ))}
              </div>
              <p className="text-xs text-slate-500">
                {qualityMode === 'Standard'
                  ? 'Recommended for smooth processing on GTX 1650.'
                  : 'Higher detail preservation with slightly slower frame rate.'}
              </p>
            </div>

            <label className="flex items-start gap-3 rounded-xl border border-slate-200 p-3 cursor-pointer">
              <input
                type="checkbox"
                checked={saveOutput}
                disabled={isRunning}
                onChange={(e) => setSaveOutput(e.target.checked)}
                className="mt-0.5 h-4 w-4 accent-blue-600"
              />
              <span className="text-xs text-slate-700">
                <strong>Save output to Results library</strong>
                <br />
                Keep the enhanced video on your local disk so you can revisit or
                download it later.
              </span>
            </label>
          </div>

          <div className="space-y-2 pt-2">
            <button
              type="button"
              disabled={!selectedFile || isRunning}
              onClick={handleStartEnhancement}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed transition"
            >
              {isRunning ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Processing Video...
                </>
              ) : (
                <>
                  <Film className="h-4 w-4" />
                  Start AI Enhancement
                </>
              )}
            </button>

            {isRunning && job && (
              <button
                type="button"
                onClick={handleCancel}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm font-medium text-rose-700 hover:bg-rose-100 transition"
              >
                <StopCircle className="h-4 w-4" />
                Stop Processing
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Real Progress Panel */}
      {job && (
        <section className="ice-card rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                {job.status === 'completed'
                  ? 'Enhancement Complete'
                  : job.status === 'failed'
                    ? 'Processing Failed'
                    : job.status === 'cancelled'
                      ? 'Processing Cancelled'
                      : 'Processing Your Video...'}
              </h3>
              <p className="text-xs text-slate-600">{job.stage_message}</p>
            </div>
            <span className="text-sm font-semibold text-blue-700">
              {job.progress_pct.toFixed(1)}% ({job.processed_frames} /{' '}
              {job.total_frames} frames)
            </span>
          </div>

          <div className="h-3 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className={`h-full transition-all duration-300 ${
                job.status === 'failed'
                  ? 'bg-rose-500'
                  : job.status === 'completed'
                    ? 'bg-emerald-500'
                    : 'bg-blue-600'
              }`}
              style={{ width: `${Math.min(100, Math.max(0, job.progress_pct))}%` }}
            />
          </div>

          {job.error && (
            <p className="text-sm text-rose-700 font-medium">{job.error}</p>
          )}

          {job.status === 'completed' && (
            <div className="space-y-6 pt-2">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="ice-panel rounded-xl p-3">
                  <p className="text-[11px] text-slate-500">Resolution</p>
                  <p className="text-sm font-semibold text-slate-900">
                    {formatResolution(job.output_resolution)}
                  </p>
                </div>
                <div className="ice-panel rounded-xl p-3">
                  <p className="text-[11px] text-slate-500">Processing Time</p>
                  <p className="text-sm font-semibold text-slate-900">
                    {(job.processing_seconds ?? 0).toFixed(2)}s
                  </p>
                </div>
                <div className="ice-panel rounded-xl p-3">
                  <p className="text-[11px] text-slate-500">Actual Speed</p>
                  <p className="text-sm font-semibold text-slate-900">
                    {(job.actual_processing_fps ?? 0).toFixed(2)} FPS
                  </p>
                </div>
                <div className="ice-panel rounded-xl p-3">
                  <p className="text-[11px] text-slate-500">Output File Size</p>
                  <p className="text-sm font-semibold text-slate-900">
                    {formatSize(job.output_size_bytes)}
                  </p>
                </div>
              </div>

              {job.audio_note && (
                <div className="rounded-xl border border-blue-200 bg-blue-50/70 px-4 py-2.5 text-xs text-slate-700 flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-blue-600 shrink-0" />
                  <span>{job.audio_note}</span>
                </div>
              )}

              {/* Comparison View Mode Switch */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1">
                  {(
                    [
                      { id: 'slider', label: 'Before / After Slider' },
                      { id: 'side', label: 'Side-by-Side Frames' },
                      { id: 'video', label: 'Video Players' },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setCompareMode(tab.id)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                        compareMode === tab.id
                          ? 'bg-white text-blue-700 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <a
                  href={videoService.getMediaUrl(job.result_id, 'download')}
                  download={`enhanced_${job.filename}`}
                  className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition"
                >
                  <Download className="h-4 w-4" />
                  Download Enhanced Video
                </a>
              </div>

              {compareMode !== 'video' && (
                <div className="space-y-4">
                  <div className="flex items-center gap-3">
                    <span className="text-xs font-medium text-slate-600 whitespace-nowrap">
                      Frame {frameIdx + 1} / {job.total_frames}
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={maxFrameIndex}
                      value={frameIdx}
                      onChange={(e) => setFrameIdx(Number(e.target.value))}
                      className="w-full accent-blue-600 cursor-pointer"
                    />
                  </div>

                  {compareMode === 'slider' ? (
                    <BeforeAfterSlider
                      originalSrc={videoService.getSyncedFrameUrl(
                        job.result_id,
                        frameIdx,
                        'original'
                      )}
                      enhancedSrc={videoService.getSyncedFrameUrl(
                        job.result_id,
                        frameIdx,
                        'improved'
                      )}
                    />
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="space-y-1.5">
                        <p className="text-xs font-semibold text-slate-600">
                          Original Frame
                        </p>
                        <img
                          src={videoService.getSyncedFrameUrl(
                            job.result_id,
                            frameIdx,
                            'original'
                          )}
                          alt="Original frame"
                          className="w-full rounded-2xl border border-slate-200 aspect-video object-contain bg-slate-50"
                        />
                      </div>
                      <div className="space-y-1.5">
                        <p className="text-xs font-semibold text-blue-700">
                          AI Enhanced Frame
                        </p>
                        <img
                          src={videoService.getSyncedFrameUrl(
                            job.result_id,
                            frameIdx,
                            'improved'
                          )}
                          alt="Enhanced frame"
                          className="w-full rounded-2xl border border-blue-200 aspect-video object-contain bg-slate-50"
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}

              {compareMode === 'video' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <p className="text-xs font-semibold text-slate-600">
                        Original Video
                      </p>
                      <video
                        controls
                        src={videoService.getMediaUrl(job.result_id, 'original')}
                        className="w-full rounded-2xl border border-slate-200 aspect-video bg-slate-950/5"
                      />
                    </div>
                    <div className="space-y-1.5">
                      <p className="text-xs font-semibold text-blue-700">
                        AI Enhanced Video
                      </p>
                      <video
                        controls
                        src={videoService.getMediaUrl(job.result_id, 'improved')}
                        className="w-full rounded-2xl border border-blue-200 aspect-video bg-slate-950/5"
                      />
                    </div>
                  </div>
                  <p className="text-xs text-slate-500">
                    Tip: If your browser does not play the saved MP4 codec directly,
                    use the Before / After Slider tab above or download the file
                    to play locally.
                  </p>
                </div>
              )}
            </div>
          )}
        </section>
      )}
    </motion.div>
  );
};
