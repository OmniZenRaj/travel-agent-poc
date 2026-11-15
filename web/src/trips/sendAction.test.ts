import {describe, expect, it, vi} from 'vitest';

import {ApiError} from '../api/client';
import type {TripView} from '../api/types';
import {makeSendAction, messageText, type SendState} from './sendAction';

const view = {trip_id: 't-1'} as TripView;
const empty: SendState = {notice: null, draft: ''};
const form = (text: string) => {
  const data = new FormData();
  data.set('text', text);
  return data;
};

function setup(send: (text: string, signal: AbortSignal) => Promise<TripView> = async () => view) {
  const deps = {send: vi.fn(send), apply: vi.fn(), addOptimistic: vi.fn(), onBusy: vi.fn()};
  return {deps, action: makeSendAction(deps)};
}

describe('makeSendAction', () => {
  it('on success shows the text at once, applies the view and clears the draft', async () => {
    const {deps, action} = setup();
    const next = await action(empty, form('  Vancouver to Toronto  '));
    expect(next).toEqual({notice: null, draft: ''});
    expect(deps.addOptimistic).toHaveBeenCalledWith('Vancouver to Toronto');
    expect(deps.send).toHaveBeenCalledWith('Vancouver to Toronto', expect.any(AbortSignal));
    expect(deps.apply).toHaveBeenCalledWith(view);
  });

  it('sends nothing for empty text', async () => {
    const {deps, action} = setup();
    expect(await action(empty, form('   '))).toEqual(empty);
    expect(deps.send).not.toHaveBeenCalled();
    expect(deps.addOptimistic).not.toHaveBeenCalled();
  });

  it('on busy keeps the draft and calls onBusy', async () => {
    const {deps, action} = setup(async () => {
      throw new ApiError(409, 'The trip is busy');
    });
    const next = await action(empty, form('hello'));
    expect(next).toEqual({
      notice: {kind: 'working', text: 'The travel agent is still working on this trip. It will update here.'},
      draft: 'hello',
    });
    expect(deps.onBusy).toHaveBeenCalledOnce();
    expect(deps.apply).not.toHaveBeenCalled();
  });

  it.each(['AbortError', 'TimeoutError'])('on %s keeps the draft and calls onBusy', async (name) => {
    const {deps, action} = setup(async () => {
      throw new DOMException('timed out', name);
    });
    const next = await action(empty, form('hello'));
    expect(next).toEqual({
      notice: {kind: 'working', text: 'This is taking longer than usual. The trip will update here when it finishes.'},
      draft: 'hello',
    });
    expect(deps.onBusy).toHaveBeenCalledOnce();
  });

  it('shows a 422 string detail and keeps the draft', async () => {
    const {deps, action} = setup(async () => {
      throw new ApiError(422, 'Message is too long');
    });
    expect(await action(empty, form('hello'))).toEqual({
      notice: {kind: 'error', text: 'Message is too long'},
      draft: 'hello',
    });
    expect(deps.onBusy).not.toHaveBeenCalled();
  });

  it('shows the generic text for a list-form 422 (no string detail) and for other failures', async () => {
    const listForm = setup(async () => {
      throw new ApiError(422, null);
    });
    expect(await listForm.action(empty, form('hello'))).toEqual({
      notice: {kind: 'error', text: 'That message could not be sent.'},
      draft: 'hello',
    });
    const network = setup(async () => {
      throw new TypeError('Failed to fetch');
    });
    expect((await network.action(empty, form('hello'))).notice).toEqual({
      kind: 'error',
      text: 'That message could not be sent.',
    });
  });

  it('does not call send again while an earlier send is unresolved, and keeps the state', async () => {
    let resolve: (v: TripView) => void = () => {};
    const {deps, action} = setup(() => new Promise<TripView>((r) => (resolve = r)));
    const first = action(empty, form('one'));
    const prev: SendState = {notice: {kind: 'error', text: 'earlier'}, draft: 'one'};
    expect(await action(prev, form('two'))).toBe(prev);
    expect(deps.send).toHaveBeenCalledTimes(1);
    resolve(view);
    await first;
    void action(empty, form('three')); // the guard is released once the first send settles
    expect(deps.send).toHaveBeenCalledTimes(2);
    resolve(view);
  });
});

describe('messageText', () => {
  it('is the trimmed text, empty for blank or missing text', () => {
    expect(messageText(form('  hi  '))).toBe('hi');
    expect(messageText(form('   '))).toBe('');
    expect(messageText(new FormData())).toBe('');
  });
});
