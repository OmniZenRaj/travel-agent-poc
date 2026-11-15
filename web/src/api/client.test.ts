import {describe, expect, it, vi} from 'vitest';

import {ApiError, createApiClient, retryRead, unwrap} from './client';

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {status, headers: {'content-type': 'application/json'}});

describe('unwrap', () => {
  it('returns data on success', () => {
    expect(unwrap({data: {ok: true}, response: json(200, {})})).toEqual({ok: true});
  });

  it('throws ApiError carrying a string detail', () => {
    const body = {detail: 'The trip is busy. Try again in a moment.'};
    const fn = () => unwrap({error: body, response: json(409, body)});
    expect(fn).toThrow(ApiError);
    try {
      fn();
    } catch (e) {
      expect((e as ApiError).status).toBe(409);
      expect((e as ApiError).detail).toBe(body.detail);
    }
  });

  it('has null detail for the list-form validation 422', () => {
    const body = {detail: [{loc: ['body', 'text'], msg: 'too long', type: 'string_too_long'}]};
    try {
      unwrap({error: body, response: json(422, body)});
      expect.unreachable();
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as ApiError).status).toBe(422);
      expect((e as ApiError).detail).toBeNull();
    }
  });
});

describe('createApiClient middleware', () => {
  const make = (status: number, token: string | null) => {
    const onUnauthorized = vi.fn();
    const fetch = vi.fn(async (_request: Request) => json(status, {detail: 'x'}));
    const client = createApiClient({baseUrl: 'http://api.test', getToken: () => token, onUnauthorized, fetch});
    return {client, onUnauthorized, fetch};
  };

  it('adds the bearer token', async () => {
    const {client, fetch} = make(200, 'tok-1');
    await client.GET('/me');
    expect(fetch.mock.calls[0][0].headers.get('Authorization')).toBe('Bearer tok-1');
  });

  it('sends no Authorization header without a token', async () => {
    const {client, fetch} = make(200, null);
    await client.GET('/me');
    expect(fetch.mock.calls[0][0].headers.has('Authorization')).toBe(false);
  });

  it('calls onUnauthorized once on 401', async () => {
    const {client, onUnauthorized} = make(401, 'tok-1');
    await client.GET('/me');
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it('does not call onUnauthorized on other errors', async () => {
    const {client, onUnauthorized} = make(409, 'tok-1');
    await client.GET('/me');
    expect(onUnauthorized).not.toHaveBeenCalled();
  });
});

describe('retryRead', () => {
  it.each([401, 403, 404, 409, 422])('does not retry a %s', (status) => {
    expect(retryRead(0, new ApiError(status, null))).toBe(false);
  });
  it('retries a 5xx or a network failure twice', () => {
    for (const error of [new ApiError(503, null), new TypeError('Failed to fetch')]) {
      expect(retryRead(0, error)).toBe(true);
      expect(retryRead(1, error)).toBe(true);
      expect(retryRead(2, error)).toBe(false);
    }
  });
});
