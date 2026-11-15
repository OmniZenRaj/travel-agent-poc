import {describe, expect, it} from 'vitest';

import {defaultFreshness, freshness} from './refreshPolicy';

describe('refresh policy', () => {
  it('never refetches on window focus by default (a snapshot, as Workday pages are)', () => {
    expect(defaultFreshness()).toEqual({staleTime: 5 * 60_000, refetchOnWindowFocus: false});
  });

  it('never treats the signed-in worker as stale', () => {
    expect(freshness('me').staleTime).toBe(Infinity);
  });

  it('keeps the trip list and a trip fresh for five minutes, without focus refetches', () => {
    expect(freshness('tripList')).toEqual({staleTime: 5 * 60_000, refetchOnWindowFocus: false});
    expect(freshness('tripDetail')).toEqual({staleTime: 5 * 60_000, refetchOnWindowFocus: false});
  });
});
