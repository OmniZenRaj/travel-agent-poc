import type {Ref} from 'react';
import {TertiaryButton} from '@workday/canvas-kit-react/button';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {BodyText, Heading} from '@workday/canvas-kit-react/text';
import {StatusIndicator} from '@workday/canvas-kit-preview-react/status-indicator';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import type {TripView} from '../api/types';
import {formatDay} from '../format';
import {approvalLabel, nextStepLine, showsApproval, type TripStage} from './stage';

const styles = {
  heading: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.xs),
  }),
  status: createStyles({
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: cssVar(system.gap.xs),
  }),
};

interface TripHeadingProps {
  view: TripView;
  stage: TripStage;
  // Focus lands here after "Request approval" (the page moves it).
  statusRef: Ref<HTMLDivElement>;
  // The trip is not polled while it waits for an approver: the traveler asks for news instead.
  onCheck: () => void;
  checking: boolean;
}

export function TripHeading({view, stage, statusRef, onCheck, checking}: TripHeadingProps) {
  const label = showsApproval(stage) && view.approval ? approvalLabel(view.approval, view.names ?? {}) : null;
  const nextStep = nextStepLine(stage, view);
  return (
    <div className={styles.heading}>
      <Heading size="large" as="h1">
        Trip, opened {formatDay(view.created_at)}
      </Heading>
      {(label || nextStep) && (
        <div className={styles.status} ref={statusRef} tabIndex={-1}>
          {label && (
            <StatusIndicator variant={label.variant}>
              <StatusIndicator.Label>{label.status}</StatusIndicator.Label>
            </StatusIndicator>
          )}
          {nextStep && <BodyText size="medium">{nextStep}</BodyText>}
          {stage === 'approval_pending' && (
            <TertiaryButton size="small" onClick={onCheck} disabled={checking}>
              {checking ? 'Checking…' : 'Check for an answer'}
            </TertiaryButton>
          )}
        </div>
      )}
      {stage === 'failed' && (
        <InformationHighlight variant="caution">
          <InformationHighlight.Icon />
          <InformationHighlight.Heading>
            The last step didn't finish. Send a message to start again.
          </InformationHighlight.Heading>
        </InformationHighlight>
      )}
    </div>
  );
}
