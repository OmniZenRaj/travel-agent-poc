import {useEffect, useRef, useState} from 'react';
import {useQueryClient, useSuspenseQuery} from '@tanstack/react-query';
import {breakpoints} from '@workday/canvas-kit-react/common';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {Toast} from '@workday/canvas-kit-react/toast';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';
import {useParams} from 'react-router';

import {useApi} from '../api/ApiProvider.tsx';
import {ApiError} from '../api/client';
import {applyView, isMovedOn, requestApproval, tripKeys, tripQuery} from '../api/trips';
import type {FlightOption, TripView} from '../api/types';
import {useSession} from '../auth/session.tsx';
import {OfferList} from './OfferList.tsx';
import {optionFromApproval} from './offers';
import {isOwner, tripStage} from './stage';
import {TripHeading} from './TripHeading.tsx';

const styles = {
  layout: createStyles({
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr)',
    gap: cssVar(system.gap.xl),
    alignItems: 'start',
    [`@media (min-width: ${breakpoints.l}px)`]: {
      gridTemplateColumns: 'minmax(0, 1fr) 24rem',
    },
  }),
  work: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.lg),
  }),
  toast: createStyles({
    position: 'fixed',
    insetBlockEnd: cssVar(system.padding.xl),
    insetInlineEnd: cssVar(system.padding.xl),
    zIndex: 10,
  }),
};

const TOAST_MS = 5000;

// The offers on show: after a pick the view no longer carries them, so the chosen flight is the approval's own.
function shownOptions(view: TripView, picking: boolean): FlightOption[] {
  if (view.approval && !picking) return [optionFromApproval(view.approval)];
  return view.options;
}

export function TripPage() {
  const {tripId = ''} = useParams();
  const client = useApi();
  const queryClient = useQueryClient();
  const {session} = useSession();
  const {data: view} = useSuspenseQuery(tripQuery(client, tripId));

  const stage = tripStage(view);
  const owner = isOwner(view, session?.workerId ?? '');
  const picking = stage === 'pick' && owner && !!view.pause_id;

  const [working, setWorking] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [toast, setToast] = useState(false);
  const [focusRequested, setFocusRequested] = useState(false);
  const statusRef = useRef<HTMLDivElement>(null);

  // The pause id comes from the view the card was drawn from: a stale screen is refused (409).
  async function choose(offerId: string | null) {
    if (!view.pause_id || working) return;
    setWorking(true);
    setNote(null);
    try {
      applyView(queryClient, await requestApproval(client, view.trip_id, view.pause_id, offerId));
      if (offerId !== null) {
        setToast(true);
        setFocusRequested(true);
      }
    } catch (error) {
      if (isMovedOn(error)) {
        await queryClient.invalidateQueries({queryKey: tripKeys.detail(view.trip_id)});
        setNote('This trip moved on. Here is where it stands now.');
      } else if (error instanceof ApiError && error.status === 422 && error.detail) {
        void queryClient.invalidateQueries({queryKey: tripKeys.detail(view.trip_id)});
        setNote(error.detail);
      } else {
        setNote('The request could not be sent. Try again.');
      }
    } finally {
      setWorking(false);
    }
  }

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(false), TOAST_MS);
    return () => clearTimeout(timer);
  }, [toast]);

  // The status line exists once the new view is drawn, so focus waits for it.
  useEffect(() => {
    if (focusRequested && statusRef.current) {
      statusRef.current.focus();
      setFocusRequested(false);
    }
  }, [focusRequested, view.approval]);

  return (
    <div className={styles.layout}>
      <div className={styles.work}>
        <TripHeading view={view} stage={stage} statusRef={statusRef} />
        {note && (
          <InformationHighlight variant="caution">
            <InformationHighlight.Icon />
            <InformationHighlight.Heading>{note}</InformationHighlight.Heading>
          </InformationHighlight>
        )}
        <OfferList options={shownOptions(view, picking)} onChoose={picking ? choose : undefined} busy={working} />
      </div>
      {/* The agent panel (Task 11) fills this region; it stacks below the work area on narrow screens. */}
      <aside aria-label="Travel agent" />
      {toast && (
        <div className={styles.toast}>
          <Toast mode="status">
            <Toast.Body>
              <Toast.Message>Approval requested</Toast.Message>
            </Toast.Body>
            <Toast.CloseIcon aria-label="Close" onClick={() => setToast(false)} />
          </Toast>
        </div>
      )}
    </div>
  );
}
