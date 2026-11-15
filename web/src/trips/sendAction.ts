import {ApiError} from '../api/client';
import {isBusy, SEND_TIMEOUT_MS} from '../api/trips';
import type {TripView} from '../api/types';

// 'working' is not a failure: the service is still busy and the trip will update by polling.
export type Notice = {kind: 'working' | 'error'; text: string};
export type SendState = {notice: Notice | null; draft: string};

interface SendDeps {
  send: (text: string, signal: AbortSignal) => Promise<TripView>;
  apply: (view: TripView) => void;
  addOptimistic: (text: string) => void;
  onBusy: () => void;
}

const BUSY = 'The travel agent is still working on this trip. It will update here.';
const TIMEOUT = 'This is taking longer than usual. The trip will update here when it finishes.';
const FAILED = 'That message could not be sent.';

const isTimeout = (error: unknown) =>
  error instanceof DOMException && (error.name === 'TimeoutError' || error.name === 'AbortError');

// The message as it will be sent; empty means nothing is sent (and nothing is asked first).
export function messageText(form: FormData): string {
  return String(form.get('text') ?? '').trim();
}

export function makeSendAction({send, apply, addOptimistic, onBusy}: SendDeps) {
  let inFlight = false; // besides the disabled button: a second submit must not start a second run

  return async (prev: SendState, form: FormData): Promise<SendState> => {
    const text = messageText(form);
    if (!text || inFlight) return prev;
    inFlight = true;
    addOptimistic(text);
    try {
      apply(await send(text, AbortSignal.timeout(SEND_TIMEOUT_MS)));
      return {notice: null, draft: ''};
    } catch (error) {
      if (isBusy(error)) {
        onBusy();
        return {notice: {kind: 'working', text: BUSY}, draft: text};
      }
      if (isTimeout(error)) {
        onBusy();
        return {notice: {kind: 'working', text: TIMEOUT}, draft: text};
      }
      return {notice: {kind: 'error', text: (error instanceof ApiError && error.detail) || FAILED}, draft: text};
    } finally {
      inFlight = false;
    }
  };
}
