/**
 * Server-side AITRILL adapter for the self-hosted Wan2.2 API.
 * Keep WAN_API_KEY on your server. Never bundle this module into browser code.
 */
export type WanSize = "1280*704" | "704*1280";
export type WanJobStatus = "queued" | "running" | "completed" | "failed";

export interface WanGeneration {
  job_id: string;
  status: "queued";
}

export interface WanJob {
  id: string;
  status: WanJobStatus;
  mode: "text-to-video" | "image-to-video";
  prompt: string;
  created_at: string;
  progress: string;
  output_url?: string;
  error?: string;
}

export interface WanClientOptions {
  baseUrl: string;
  apiKey: string;
  fetcher?: typeof fetch;
}

export function createWanClient(options: WanClientOptions) {
  const baseUrl = options.baseUrl.replace(/\/+$/, "");
  const fetcher = options.fetcher ?? fetch;

  if (!options.apiKey || options.apiKey.length < 24) {
    throw new Error("A strong server-side Wan API key is required.");
  }
  if (!/^https?:\/\//i.test(baseUrl)) {
    throw new Error("WAN_API_URL must be an absolute HTTP(S) URL.");
  }

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const response = await fetcher(`${baseUrl}${path}`, {
      ...init,
      headers: {
        "X-API-Key": options.apiKey,
        ...init.headers,
      },
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof payload?.detail === "string" ? payload.detail : response.statusText;
      throw new Error(`Wan API ${response.status}: ${detail}`);
    }
    return payload as T;
  }

  async function getGeneration(jobId: string) {
    if (!/^[a-f0-9]{32}$/i.test(jobId)) throw new Error("Invalid generation job ID.");
    return request<WanJob>(`/v1/generations/${jobId}`);
  }

  return {
    createTextGeneration(input: { prompt: string; size?: WanSize; frame_num?: number }) {
      return request<WanGeneration>("/v1/generations/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      });
    },

    createImageGeneration(input: {
      prompt: string;
      image: Blob;
      filename?: string;
      size?: WanSize;
      frame_num?: number;
    }) {
      const query = new URLSearchParams({
        prompt: input.prompt,
        size: input.size ?? "1280*704",
        frame_num: String(input.frame_num ?? 121),
      });
      const form = new FormData();
      form.append("image", input.image, input.filename ?? "reference-image.png");
      return request<WanGeneration>(`/v1/generations/image?${query}`, {
        method: "POST",
        body: form,
      });
    },

    getGeneration,

    async downloadVideo(jobId: string) {
      const job = await getGeneration(jobId);
      if (job.status !== "completed" || !job.output_url) {
        throw new Error("This generation is not complete yet.");
      }
      const response = await fetcher(`${baseUrl}${job.output_url}`, {
        headers: { "X-API-Key": options.apiKey },
      });
      if (!response.ok) throw new Error(`Video download failed: ${response.status}`);
      return response;
    },
  };
}
