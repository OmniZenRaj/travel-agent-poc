import {useActionState, useMemo, useOptimistic} from 'react';
import {useQueryClient} from '@tanstack/react-query';
import {Heading} from '@workday/canvas-kit-react/text';
import {BodyText} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import {useApi} from '../api/ApiProvider.tsx';
import {applyView, sendMessage, tripKeys} from '../api/trips';
import type {TripView} from '../api/types';
import {Composer} from './Composer.tsx';
import {Conversation} from './Conversation.tsx';
import {makeSendAction, type SendState} from './sendAction';
import type {TripStage} from './stage';

const styles = {
  panel: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.lg),
  }),
};

const START: SendState = {notice: null, draft: ''};

interface AgentPanelProps {
  view: TripView;
  stage: TripStage;
  owner: boolean;
}

// The send state and the pending turn live here because the conversation and the composer both read them.
export function AgentPanel({view, stage, owner}: AgentPanelProps) {
  const client = useApi();
  const queryClient = useQueryClient();
  const tripId = view.trip_id;
  const [pendingText, addOptimistic] = useOptimistic<string | null, string>(null, (_, text) => text);

  // One action for the life of the trip, so its in-flight guard survives re-renders.
  const sendAction = useMemo(
    () =>
      makeSendAction({
        send: (text, signal) => sendMessage(client, tripId, text, signal),
        apply: (next) => applyView(queryClient, next),
        addOptimistic,
        onBusy: () => void queryClient.invalidateQueries({queryKey: tripKeys.detail(tripId)}),
      }),
    [client, queryClient, tripId, addOptimistic],
  );
  const [state, formAction, pending] = useActionState(sendAction, START);

  const turns = view.messages;
  return (
    <aside aria-label="Travel agent" className={styles.panel}>
      <Heading size="small" as="h2">
        Travel agent
      </Heading>
      {turns.length === 0 && !pendingText && owner && (
        <BodyText size="small">Tell the travel agent where and when you want to travel.</BodyText>
      )}
      <Conversation turns={turns} pendingText={pendingText} working={pending || view.busy} />
      <Composer view={view} stage={stage} owner={owner} state={state} formAction={formAction} />
    </aside>
  );
}
