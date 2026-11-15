import type {TripView} from '../api/types';
import {chooseFailure} from './offers';

export type ChooseState = {note: string | null};

interface ChooseDeps {
  request: (pauseId: string, offerId: string | null) => Promise<TripView>;
  apply: (view: TripView) => void;
  // A flight was chosen (not "None of these"): the page shows the toast and moves focus.
  onRequested: () => void;
  refetch: () => Promise<void>;
}

// The pick from any card or "None of these". The form carries the pause id of the view it was drawn
// from, so a stale screen is refused (409). `offer_id` absent means "None of these".
export function makeChooseAction({request, apply, onRequested, refetch}: ChooseDeps) {
  let inFlight = false; // besides the disabled buttons: one pick at a time from any form
  const answered = new Set<string>(); // useActionState queues a second submit to run after the first

  return async (prev: ChooseState, form: FormData): Promise<ChooseState> => {
    const pauseId = form.get('pause_id');
    if (typeof pauseId !== 'string' || !pauseId || inFlight || answered.has(pauseId)) return prev;
    const offer = form.get('offer_id');
    const offerId = typeof offer === 'string' ? offer : null;
    inFlight = true;
    try {
      apply(await request(pauseId, offerId));
      answered.add(pauseId);
      if (offerId !== null) onRequested();
      return {note: null};
    } catch (error) {
      const failure = chooseFailure(error);
      if (failure.refetch) await refetch();
      return {note: failure.message};
    } finally {
      inFlight = false;
    }
  };
}
