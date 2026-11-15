import {QueryClient} from '@tanstack/react-query';
import {describe, expect, it} from 'vitest';

import {ApiError} from './client';
import {applyView, isBusy, isMovedOn, tripKeys, tripPollInterval} from './trips';
import type {TripView} from './types';

const view = (over: Partial<TripView> = {}): TripView => ({
  trip_id: 't-1',
  owner_id: 'W-1001',
  participants: ['W-1001'],
  created_at: '2026-11-15T10:00:00Z',
  busy: false,
  failed: false,
  messages: [],
  options: [],
  ...over,
});

describe('tripPollInterval', () => {
  it('polls every 2s while the trip is busy', () => {
    expect(tripPollInterval(view({busy: true}))).toBe(2000);
  });
  it('does not poll while waiting for an approver (the traveler checks for an answer)', () => {
    expect(tripPollInterval(view({waiting_for: 'approval'}))).toBe(false);
  });
  it('does not poll while waiting for a pick', () => {
    expect(tripPollInterval(view({waiting_for: 'pick'}))).toBe(false);
  });
  it('does not poll without a view', () => {
    expect(tripPollInterval(undefined)).toBe(false);
  });
  it('busy wins over an approval wait', () => {
    expect(tripPollInterval(view({busy: true, waiting_for: 'approval'}))).toBe(2000);
  });
});

describe('409 classification', () => {
  const busy = new ApiError(409, 'The trip is busy with another request; try again in a moment');
  const notWaiting = new ApiError(409, 'the trip is not waiting for an answer');
  const wrongPause = new ApiError(409, 'the trip is no longer waiting at that pause');
  const conflict = new ApiError(409, "The trip's record and its conversation disagree; it needs looking at");

  it('isMovedOn is true for both pause texts only', () => {
    expect(isMovedOn(notWaiting)).toBe(true);
    expect(isMovedOn(wrongPause)).toBe(true);
    expect(isMovedOn(busy)).toBe(false);
    expect(isMovedOn(conflict)).toBe(false);
    expect(isMovedOn(new ApiError(500, 'the trip is not waiting for an answer'))).toBe(false);
    expect(isMovedOn(new Error('x'))).toBe(false);
    expect(isMovedOn(new ApiError(409, null))).toBe(false);
  });
  it('isBusy is true for the busy text only', () => {
    expect(isBusy(busy)).toBe(true);
    expect(isBusy(notWaiting)).toBe(false);
    expect(isBusy(conflict)).toBe(false);
    expect(isBusy(new ApiError(503, 'busy'))).toBe(false);
    expect(isBusy(undefined)).toBe(false);
  });
});

describe('applyView', () => {
  it('writes the detail key and invalidates the list', async () => {
    const qc = new QueryClient();
    qc.setQueryData(tripKeys.list(), {trips: []});
    const v = view();
    applyView(qc, v);
    expect(qc.getQueryData(tripKeys.detail('t-1'))).toEqual(v);
    expect(qc.getQueryState(tripKeys.list())?.isInvalidated).toBe(true);
    expect(qc.getQueryState(tripKeys.detail('t-1'))?.isInvalidated).toBe(false);
  });
});
