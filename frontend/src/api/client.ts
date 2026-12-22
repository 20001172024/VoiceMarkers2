import type { ErrorBody, PredictionResponse } from "./types";

export const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://localhost:8000";

/** An error the person can act on: `message` is already written for them. */
export class ApiError extends Error {
  constructor(
    public readonly code: string,
    message: string,
    public readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// The free backend host sleeps when idle. While it wakes up (up to about a
// minute) it can fail fast with its own 502/503/504 page, or with no CORS
// headers, which the browser reports as a network error. Those failures are
// retried; errors from the app itself (JSON bodies) are not.
export const RETRY_FOR_MS = 90_000;
export const RETRY_DELAY_MS = 3_000;
const HOST_STATUSES = new Set([502, 503, 504]);

export interface RetryOptions {
  retryForMs?: number;
  retryDelayMs?: number;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function attempt<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new ApiError(
      "network_error",
      "Could not reach the analysis server. Check your connection and try again.",
    );
  }
  if (response.ok) return (await response.json()) as T;

  let body: ErrorBody | undefined;
  try {
    body = (await response.json()) as ErrorBody;
  } catch {
    body = undefined;
  }
  throw new ApiError(
    body?.error?.code ?? "http_error",
    body?.error?.message ?? `The server returned an error (${response.status}).`,
    response.status,
  );
}

/** True for failures that come from the host (asleep or starting), not from the app. */
function isHostFailure(error: unknown): boolean {
  if (!(error instanceof ApiError)) return false;
  if (error.code === "network_error") return true;
  return error.code === "http_error" && HOST_STATUSES.has(error.status ?? 0);
}

async function request<T>(
  path: string,
  init?: RequestInit,
  { retryForMs = RETRY_FOR_MS, retryDelayMs = RETRY_DELAY_MS }: RetryOptions = {},
): Promise<T> {
  const deadline = Date.now() + retryForMs;
  for (;;) {
    try {
      return await attempt<T>(path, init);
    } catch (error) {
      if (!isHostFailure(error) || Date.now() + retryDelayMs > deadline) throw error;
      await sleep(retryDelayMs);
    }
  }
}

/** Start waking the backend early (fire and forget), so the first analysis is faster. */
export function wakeServer(): void {
  fetch(`${API_BASE_URL}/health`).catch(() => undefined);
}

/** Send a recording as the raw request body; it is analysed in memory and never stored. */
// Retrying is safe: the server keeps nothing from a request.
export function predictAudio(audio: Blob, retry?: RetryOptions): Promise<PredictionResponse> {
  return request<PredictionResponse>(
    "/predict/audio",
    {
      method: "POST",
      headers: { "Content-Type": audio.type || "application/octet-stream" },
      body: audio,
    },
    retry,
  );
}
