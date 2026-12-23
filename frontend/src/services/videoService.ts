import { apiRequest, buildApiUrl } from './api';
import type {
  ImageEnhanceResponse,
  ResultsListResponse,
  VideoEnhancementJob,
} from '../types/api';

export const videoService = {
  uploadVideoForEnhancement: (
    file: File,
    qualityMode: 'Standard' | 'High',
    saveOutput: boolean
  ) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('quality_mode', qualityMode);
    formData.append('save_output', saveOutput ? 'true' : 'false');

    return apiRequest<VideoEnhancementJob>('/api/videos/enhance', {
      method: 'POST',
      includeToken: true,
      timeoutMs: 60000,
      body: formData,
    });
  },

  getJobStatus: (jobId: string) =>
    apiRequest<VideoEnhancementJob>(`/api/videos/jobs/${encodeURIComponent(jobId)}`, {
      timeoutMs: 5000,
    }),

  cancelJob: (jobId: string) =>
    apiRequest<VideoEnhancementJob>(`/api/videos/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
      includeToken: true,
      timeoutMs: 5000,
    }),

  listResults: () => apiRequest<ResultsListResponse>('/api/results', { timeoutMs: 5000 }),

  getMediaUrl: (resultId: string, kind: 'original' | 'improved' | 'download') =>
    buildApiUrl(`/api/videos/${encodeURIComponent(resultId)}/media/${kind}`),

  getSyncedFrameUrl: (resultId: string, frameIdx: number, kind: 'original' | 'improved') =>
    buildApiUrl(
      `/api/videos/${encodeURIComponent(resultId)}/frame/${frameIdx}?kind=${kind}`
    ),

  enhanceSingleImage: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return apiRequest<ImageEnhanceResponse>('/api/images/enhance', {
      method: 'POST',
      includeToken: true,
      timeoutMs: 30000,
      body: formData,
    });
  },
};
