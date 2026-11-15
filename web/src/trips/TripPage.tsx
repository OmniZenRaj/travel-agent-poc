import {useActionState, useEffect, useMemo, useRef, useState} from 'react';
import {useIsFetching, useQueryClient, useSuspenseQuery} from '@tanstack/react-query';
import {breakpoints} from '@workday/canvas-kit-react/common';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {Toast} from '@workday/canvas-kit-react/toast';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';
import {useParams} from 'react-router';

import {useApi} from '../api/ApiProvider.tsx';
import {applyView, requestApproval, tripKeys, tripQuery} from '../api/trips';
import {useSession} from '../auth/session.tsx';
import {AgentPanel} from './AgentPanel.tsx';
import {OfferList} from './OfferList.tsx';
import {makeChooseAction, type ChooseState} from './chooseAction';
import {shownOptions} from './offers';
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
const START: ChooseState = {note: null};

export function TripPage() {
  const {tripId = ''} = useParams();
  const client = useApi();
  const queryClient = useQueryClient();
  const {session} = useSession();
  const {data: view} = useSuspenseQuery(tripQuery(client, tripId));
  const checking = useIsFetching({queryKey: tripKeys.detail(tripId)}) > 0;

  const stage = tripStage(view);
  const owner = isOwner(view, session?.workerId ?? '');
  const picking = stage === 'pick' && owner && !!view.pause_id;

  const [toast, setToast] = useState(false);
  const [focusRequested, setFocusRequested] = useState(false);
  const statusRef = useRef<HTMLDivElement>(null);

  // One action for the life of the trip, so its guard survives re-renders. `pending` is true from the
  // submit until the pick settles, for every card and "None of these" alike.
  const chooseAction = useMemo(
    () =>
      makeChooseAction({
        request: (pauseId, offerId) => requestApproval(client, tripId, pauseId, offerId),
        apply: (next) => applyView(queryClient, next),
        onRequested: () => {
          setToast(true);
          setFocusRequested(true);
        },
        refetch: () => queryClient.invalidateQueries({queryKey: tripKeys.detail(tripId)}),
      }),
    [client, queryClient, tripId],
  );
  const [{note}, pickAction, pending] = useActionState(chooseAction, START);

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
        <TripHeading
          view={view}
          stage={stage}
          statusRef={statusRef}
          onCheck={() => void queryClient.invalidateQueries({queryKey: tripKeys.detail(tripId)})}
          checking={checking}
        />
        {note && (
          <InformationHighlight variant="caution" role="alert">
            <InformationHighlight.Icon />
            <InformationHighlight.Heading>{note}</InformationHighlight.Heading>
          </InformationHighlight>
        )}
        <OfferList
          options={shownOptions(view, stage)}
          pick={picking && view.pause_id ? {action: pickAction, pauseId: view.pause_id} : undefined}
          busy={pending}
        />
      </div>
      <AgentPanel view={view} stage={stage} owner={owner} />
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
