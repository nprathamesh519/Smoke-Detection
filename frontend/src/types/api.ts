export type BackendLifecycleState =
  | 'BACKEND_OFFLINE'
  | 'BACKEND_STARTING'
  | 'BACKEND_READY'
  | 'AI_MODELS_LOADING'
  | 'AI_MODELS_READY'
  | 'AI_MODEL_ERROR'
  | 'BACKEND_ERROR';

export interface HealthResponse {
  status: string;
  phase?: string;
  service?: string;
  timestamp?: string;
  model_status?: string;
  storage_status?: string;
  device?: string;
  startup_state?: BackendLifecycleState | string;
  startup_message?: string;
  startup_duration_ms?: number | null;
  last_error?: string | null;
}

export interface GpuStatusResponse {
  status: string;
  pytorch_version?: string;
  cuda_available: boolean;
  cuda_runtime_version?: string | null;
  cudnn_version?: string | null;
  device_count?: number;
  device_name?: string | null;
  total_vram_mb?: number;
  allocated_vram_mb?: number;
  reserved_vram_mb?: number;
  free_vram_mb?: number;
  selected_device?: string;
  fallback_mode?: boolean;
  message?: string;
}

export interface StorageDiskUsage {
  total_gb?: number;
  used_gb?: number;
  free_gb?: number;
}

export interface StorageStatusResponse {
  storage_status: string;
  provider?: string;
  supabase_configured: boolean;
  supabase_connected: boolean;
  supabase_url?: string | null;
  bucket?: string | null;
  bucket_exists: boolean;
  bucket_private?: boolean | null;
  message?: string;
  instructions?: string[];
  local_storage?: {
    dataset_dir?: string;
    structure_complete?: boolean;
    missing_subdirs?: string[];
    dataset_file_count?: number;
    disk_usage?: StorageDiskUsage;
  };
}

export interface ModelStatusResponse {
  model_status: string;
  status_indicator: string;
  model_name: string;
  trained: boolean;
  loaded: boolean;
  checkpoint_loaded_once?: boolean;
  load_count?: number;
  checkpoint_path?: string;
  checkpoint_exists?: boolean;
  epoch?: number | null;
  total_parameters?: number;
  parameter_size_mb?: number;
  device: string;
  precision: string;
  enhancement_enabled: boolean;
  last_gpu_error?: string | null;
  message?: string;
}

export interface CameraStatusResponse {
  camera_status: string;
  status_indicator: string;
  connected: boolean;
  active: boolean;
  source_type?: string | null;
  source?: string | null;
  capture_resolution?: {
    width: number;
    height: number;
  };
  queue_size?: number;
  max_frame_queue?: number;
  dropped_frames?: number;
  frames_received?: number;
  frames_processed?: number;
  last_error?: string | null;
  message?: string;
}

export interface StreamValidateResponse {
  valid: boolean;
  source_url_masked: string;
  width?: number | null;
  height?: number | null;
  message: string;
}

export interface SystemStatusResponse {
  status: string;
  phase?: string;
  timestamp?: string;
  status_indicator?: string;
  device: string;
  precision: string;
  enhancement_enabled: boolean;
  lan_mode?: boolean;
  bind_host?: string;
  port?: number;
  lan_ipv4?: string | null;
  token_required?: boolean;
  token_configured?: boolean;
  cors_origins?: string[];
  model?: ModelStatusResponse;
  camera?: CameraStatusResponse;
  performance?: {
    last_inference_ms?: number;
    avg_inference_ms?: number;
    avg_fps?: number;
    frames_processed?: number;
    [key: string]: unknown;
  };
}

export interface VideoResolution {
  width: number;
  height: number;
}

export interface VideoEnhancementJob {
  job_id: string;
  result_id: string;
  filename: string;
  quality_mode: 'Standard' | 'High';
  save_output: boolean;
  status: 'queued' | 'processing' | 'completed' | 'cancelled' | 'failed';
  stage_message: string;
  processed_frames: number;
  total_frames: number;
  progress_pct: number;
  input_resolution: VideoResolution | null;
  output_resolution: VideoResolution | null;
  fps: number | null;
  processing_seconds: number | null;
  actual_processing_fps: number | null;
  output_size_bytes: number | null;
  audio_preserved: boolean;
  audio_note?: string | null;
  created_at: string;
  error?: string | null;
}

export interface SavedResultItem {
  id: string;
  filename: string;
  created_at: string;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  frame_count?: number | null;
  duration_sec?: number | null;
  processing_seconds?: number | null;
  actual_processing_fps?: number | null;
  avg_frame_delay_ms?: number | null;
  output_size_bytes?: number | null;
  audio_preserved: boolean;
}

export interface ResultsListResponse {
  results: SavedResultItem[];
  count: number;
}

export interface ImageEnhanceResponse {
  filename: string;
  width: number;
  height: number;
  inference_ms: number;
  total_latency_ms: number;
  original_data_url: string;
  enhanced_data_url: string;
}

export interface FrameUploadResponse {
  accepted: boolean;
  frame_seq?: number;
  status_indicator?: string;
  enhancement_applied?: boolean;
  inference_ms?: number;
  total_latency_ms?: number;
  warning?: string | null;
}

export interface EvaluationMetricStats {
  mean?: number;
  median?: number;
  std?: number;
  min?: number;
  max?: number;
}

export interface DatasetEvalBlock {
  count?: number;
  original_psnr?: EvaluationMetricStats | number;
  enhanced_psnr?: EvaluationMetricStats | number;
  psnr_improvement?: EvaluationMetricStats | number;
  original_ssim?: EvaluationMetricStats | number;
  enhanced_ssim?: EvaluationMetricStats | number;
  ssim_improvement?: EvaluationMetricStats | number;
  original_mae?: EvaluationMetricStats | number;
  enhanced_mae?: EvaluationMetricStats | number;
  [key: string]: unknown;
}

export interface EvaluationSummaryResponse {
  available: boolean;
  validation_summary: Record<string, DatasetEvalBlock> | null;
  benchmark: Record<string, unknown> | null;
  comparison_images: Array<{
    name: string;
    url: string;
  }>;
}

export interface PersonDetectionItem {
  bbox: [number, number, number, number];
  confidence: number;
  class_id: number;
  label: string;
  track_id: number | null;
}

export interface TrackingSummary {
  current_visible_people: number;
  unique_tracked_people: number;
  total_detection_events: number;
  active_track_ids: number[];
}

export interface FaceDetectionItem {
  bbox: [number, number, number, number];
  confidence: number;
}

export interface FaceCropEnhancementItem {
  bbox: [number, number, number, number];
  confidence: number;
  width: number;
  height: number;
  enhancement_applied: boolean;
  label: string;
  original_data_url: string;
  enhanced_data_url: string;
}

export interface AlertEventItem {
  alert_id: string;
  timestamp: string;
  message: string;
  visible_people_count: number;
  max_confidence: number;
  track_ids: number[];
  severity: string;
}

export interface PipelineLatencies {
  smoke_enhancement_ms?: number | null;
  person_detection_ms?: number | null;
  face_detection_ms?: number | null;
  face_enhancement_ms?: number | null;
  total_pipeline_ms?: number | null;
}

export interface DetectionAnalysisSnapshot {
  frame_id: number;
  timestamp: string | null;
  operating_mode: 'mode_1' | 'mode_2' | 'mode_3';
  detection_source?: string;
  enhancement_enabled?: boolean;
  person_detections: PersonDetectionItem[];
  current_people_count: number;
  tracking: TrackingSummary;
  face_detections: FaceDetectionItem[];
  face_count: number;
  face_enhancement_enabled: boolean;
  face_crops_count: number;
  alert_triggered: AlertEventItem | null;
  latencies_ms: PipelineLatencies;
  errors: string[];
}

export interface PipelineConfigState {
  operating_mode: 'mode_1' | 'mode_2' | 'mode_3';
  available_modes: Record<string, string>;
  smoke_enhancement_enabled: boolean;
  person_detection_enabled: boolean;
  person_tracking_enabled: boolean;
  face_detection_enabled: boolean;
  face_enhancement_enabled: boolean;
  alerts_enabled: boolean;
  detection_source: 'enhanced' | 'original';
  person_detector: {
    model_name: string;
    loaded: boolean;
    load_count: number;
    device: string;
    model_size_mb?: number | null;
    confidence_threshold: number;
    iou_threshold: number;
    last_error?: string | null;
  };
  face_detector: {
    model_name: string;
    loaded: boolean;
    confidence_threshold: number;
    last_error?: string | null;
  };
  face_enhancer: {
    model_name: string;
    loaded: boolean;
    vram_required_mb: number;
  };
  alert_service: {
    enabled: boolean;
    cooldown_seconds: number;
    total_alerts_stored: number;
  };
}

export interface DetectionStatusResponse {
  config: PipelineConfigState;
  latest: DetectionAnalysisSnapshot;
}

export interface AlertsListResponse {
  enabled: boolean;
  alerts: AlertEventItem[];
  count: number;
}

export interface FacesLatestResponse {
  face_detection_enabled: boolean;
  face_enhancement_enabled: boolean;
  faces: FaceDetectionItem[];
  crops: FaceCropEnhancementItem[];
}

export interface ImageAnalysisResponse {
  filename: string;
  width: number;
  height: number;
  original_data_url: string;
  annotated_data_url: string;
  analysis: DetectionAnalysisSnapshot;
  face_crops: FaceCropEnhancementItem[];
}
