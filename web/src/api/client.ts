import createClient, {type Client} from 'openapi-fetch';

import type {paths} from './schema';

// In dev the trip service runs on its own port. A production build is served by the trip service
// itself (api.py, UI_DIST), so it calls its own origin: '' makes every path relative.
export const API_BASE_URL: string =
  import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8080' : '');

export class ApiError extends Error {
  status: number;
  // The service's reason, when it gave one as text. FastAPI's own validation 422 carries a list: null then.
  detail: string | null;

  constructor(status: number, detail: string | null) {
    super(detail ?? `Request failed with status ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

// A read the service refused (4xx) will be refused again; a 5xx or a network failure is tried twice more.
export function retryRead(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiError && error.status < 500) return false;
  return failureCount < 2;
}

export interface ApiClientOptions {
  baseUrl: string;
  getToken: () => string | null;
  onUnauthorized: () => void;
  // Only for tests: a stand-in for the global fetch.
  fetch?: (request: Request) => Promise<Response>;
}

export function createApiClient({baseUrl, getToken, onUnauthorized, fetch}: ApiClientOptions): Client<paths> {
  const client = createClient<paths>({baseUrl, fetch});
  client.use({
    onRequest({request}) {
      const token = getToken();
      if (token) request.headers.set('Authorization', `Bearer ${token}`);
      return request;
    },
    onResponse({response}) {
      if (response.status === 401) onUnauthorized();
      return response;
    },
  });
  return client;
}

export function unwrap<T>(result: {data?: T; error?: unknown; response: Response}): T {
  if (result.error !== undefined || result.data === undefined) {
    const body = result.error as {detail?: unknown} | null | undefined;
    const detail = typeof body?.detail === 'string' ? body.detail : null;
    throw new ApiError(result.response.status, detail);
  }
  return result.data;
}
