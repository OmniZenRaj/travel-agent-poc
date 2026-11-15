import {useState} from 'react';
import {AccessibleHide} from '@workday/canvas-kit-react/common';
import {BodyText, Subtext} from '@workday/canvas-kit-react/text';
import {LoadingSparkles} from '@workday/canvas-kit-preview-react/loading-sparkles';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import type {ConversationTurn} from '../api/types';
import {ResponseFeedback} from './ResponseFeedback.tsx';

const styles = {
  list: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.lg),
  }),
  traveler: createStyles({
    alignSelf: 'flex-end',
    maxWidth: '85%',
    padding: cssVar(system.padding.md),
    borderRadius: cssVar(system.shape.lg),
    backgroundColor: cssVar(system.color.bg.alt.softer),
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
  }),
  agent: createStyles({
    alignSelf: 'flex-start',
    maxWidth: '95%',
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.xs),
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
  }),
  // LoadingSparkles animates without checking prefers-reduced-motion, so show them still.
  still: createStyles({
    '@media (prefers-reduced-motion: reduce)': {
      '& [data-part="sparkle"]': {animation: 'none', opacity: 1, transform: 'none'},
    },
  }),
};

interface ConversationProps {
  turns: ConversationTurn[];
  pendingText: string | null;
  working: boolean;
}

export function Conversation({turns, pendingText, working}: ConversationProps) {
  // The reply is announced when the work ends with a new agent turn (state adjusted during render,
  // not in an effect). A failed or timed-out send ends the work without one.
  const agentTurns = turns.filter((turn) => turn.speaker === 'assistant').length;
  const [wasWorking, setWasWorking] = useState(working);
  const [turnsAtStart, setTurnsAtStart] = useState(agentTurns);
  const [replied, setReplied] = useState(false);
  if (working !== wasWorking) {
    setWasWorking(working);
    if (working) {
      setTurnsAtStart(agentTurns);
      setReplied(false);
    } else {
      setReplied(agentTurns > turnsAtStart);
    }
  }

  const lastAgent = turns.findLastIndex((turn) => turn.speaker === 'assistant');

  return (
    <div className={styles.list}>
      {turns.map((turn, index) =>
        turn.speaker === 'traveler' ? (
          <BodyText key={index} size="small" className={styles.traveler}>
            {turn.text}
          </BodyText>
        ) : (
          <div key={index} className={styles.agent}>
            <BodyText size="small">{turn.text}</BodyText>
            <ResponseFeedback />
            {index === lastAgent && <Subtext size="medium">AI-generated. Review before use.</Subtext>}
          </div>
        ),
      )}
      {pendingText && (
        <BodyText size="small" className={styles.traveler}>
          {pendingText}
        </BodyText>
      )}
      {/* The page's one live region: it stays in the page so a screen reader hears what changes in it. */}
      <div role="status">
        {working && <LoadingSparkles role="img" aria-label="Travel agent is working" cs={styles.still} />}
        {!working && replied && <AccessibleHide>Travel agent replied</AccessibleHide>}
      </div>
    </div>
  );
}
