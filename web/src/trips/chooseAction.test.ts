import {describe, expect, it, vi} from 'vitest';

import {ApiError} from '../api/client';
import type {TripView} from '../api/types';
import {makeChooseAction, type ChooseState} from './chooseAction';
import {MOVED_ON_NOTE} from './offers';

const view = {trip_id: 't-1'} as TripView;
const empty: ChooseState = {note: null};
const pick = (pauseId: string, offerId?: string) => {
  const data = new FormData();
  data.set('pause_id', pauseId);
  if (offerId !== undefined) data.set('offer_id', offerId);
  return data;
};

function setup(request: (pauseId: string, offerId: string | null) => Promise<TripView> = async () => view) {
  const deps = {
    request: vi.fn(request),
    apply: vi.fn(),
    onRequested: vi.fn(),
    refetch: vi.fn(async () => {}),
  };
  return {deps, action: makeChooseAction(deps)};
}

describe('makeChooseAction', () => {
  it('requests approval for the offer, applies the view and announces it', async () => {
    const {deps, action} = setup();
    expect(await action({note: 'earlier'}, pick('p-1', 'o-1'))).toEqual(empty);
    expect(deps.request).toHaveBeenCalledWith('p-1', 'o-1');
    expect(deps.apply).toHaveBeenCalledWith(view);
    expect(deps.onRequested).toHaveBeenCalledOnce();
  });

  it('sends "None of these" as a null offer and does not announce a request', async () => {
    const {deps, action} = setup();
    await action(empty, pick('p-1'));
    expect(deps.request).toHaveBeenCalledWith('p-1', null);
    expect(deps.onRequested).not.toHaveBeenCalled();
  });

  it('sends nothing without a pause id', async () => {
    const {deps, action} = setup();
    expect(await action(empty, new FormData())).toBe(empty);
    expect(deps.request).not.toHaveBeenCalled();
  });

  it('does not call request again while an earlier pick is unresolved', async () => {
    let resolve: (v: TripView) => void = () => {};
    const {deps, action} = setup(() => new Promise<TripView>((r) => (resolve = r)));
    const first = action(empty, pick('p-1', 'o-1'));
    const prev: ChooseState = {note: 'earlier'};
    expect(await action(prev, pick('p-1', 'o-2'))).toBe(prev);
    expect(await action(prev, pick('p-1'))).toBe(prev);
    expect(deps.request).toHaveBeenCalledTimes(1);
    resolve(view);
    await first;
  });

  it('does not answer the same pause twice (a queued second pick runs after the first)', async () => {
    const {deps, action} = setup();
    await action(empty, pick('p-1', 'o-1'));
    expect(await action(empty, pick('p-1', 'o-2'))).toBe(empty);
    expect(deps.request).toHaveBeenCalledTimes(1);
    await action(empty, pick('p-2', 'o-3')); // a new pause can be answered
    expect(deps.request).toHaveBeenCalledTimes(2);
  });

  it('lets the same pause be tried again after a failure', async () => {
    const {deps, action} = setup(async () => {
      throw new TypeError('Failed to fetch');
    });
    expect(await action(empty, pick('p-1', 'o-1'))).toEqual({note: 'The request could not be sent. Try again.'});
    await action(empty, pick('p-1', 'o-1'));
    expect(deps.request).toHaveBeenCalledTimes(2);
    expect(deps.refetch).not.toHaveBeenCalled();
  });

  it('refetches and says so when the trip moved on', async () => {
    const {deps, action} = setup(async () => {
      throw new ApiError(409, 'The trip is not waiting for an answer');
    });
    expect(await action(empty, pick('p-1', 'o-1'))).toEqual({note: MOVED_ON_NOTE});
    expect(deps.refetch).toHaveBeenCalledOnce();
    expect(deps.apply).not.toHaveBeenCalled();
  });
});
