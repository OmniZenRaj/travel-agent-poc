import {SecondaryButton} from '@workday/canvas-kit-react/button';
import {Card} from '@workday/canvas-kit-react/card';
import {BodyText, Heading, Subtext} from '@workday/canvas-kit-react/text';
import {StatusIndicator} from '@workday/canvas-kit-preview-react/status-indicator';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import type {FlightOption, FlightOptionLeg} from '../api/types';
import {formatDuration, formatFee, formatLocalTime, formatMoney} from '../format';
import {CABIN_LABELS, formatStops} from './offers';

const styles = {
  top: createStyles({
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: cssVar(system.gap.md),
    flexWrap: 'wrap',
  }),
  legs: createStyles({
    display: 'grid',
    gridTemplateColumns: 'repeat(7, max-content)',
    columnGap: cssVar(system.gap.lg),
    rowGap: cssVar(system.gap.xs),
    overflowX: 'auto',
  }),
  legRow: createStyles({display: 'contents'}),
  bottom: createStyles({
    display: 'flex',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: cssVar(system.gap.md),
    flexWrap: 'wrap',
  }),
  fees: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.xs),
  }),
  reasons: createStyles({
    margin: 0,
    paddingInlineStart: cssVar(system.padding.xl),
  }),
};

function LegRow({label, leg}: {label: string; leg: FlightOptionLeg}) {
  return (
    <div className={styles.legRow}>
      <BodyText size="medium" fontWeight="bold">
        {label}
      </BodyText>
      <BodyText size="medium">{formatLocalTime(leg.depart)}</BodyText>
      <BodyText size="medium">{leg.origin}</BodyText>
      <BodyText size="medium">{leg.destination}</BodyText>
      <BodyText size="medium">{formatStops(leg.stops)}</BodyText>
      <BodyText size="medium">{formatDuration(leg.duration)}</BodyText>
      <BodyText size="medium">{CABIN_LABELS[leg.cabin]}</BodyText>
    </div>
  );
}

function feeLine(kind: 'Refund' | 'Change', allowed: boolean | null, fee: FlightOption['refund_fee']): string {
  if (allowed === false) return `Not ${kind === 'Refund' ? 'refundable' : 'changeable'}`;
  return `${kind} fee: ${formatFee(fee)}`;
}

// The page's pick action and the pause the offers were drawn from (a stale pause is refused, 409).
export interface Pick {
  action: (form: FormData) => void;
  pauseId: string;
}

interface OfferCardProps {
  option: FlightOption;
  // Present only when the viewer may pick (display only: the service decides).
  pick?: Pick;
  busy?: boolean;
}

export function OfferCard({option, pick, busy = false}: OfferCardProps) {
  const headingId = `offer-${option.offer_id}`;
  return (
    <Card as="article" aria-labelledby={headingId}>
      <div className={styles.top}>
        <Card.Heading as="h3" id={headingId}>
          {option.airline}
        </Card.Heading>
        <StatusIndicator variant={option.in_policy ? 'positive' : 'caution'}>
          <StatusIndicator.Label>{option.in_policy ? 'In policy' : 'Out of policy'}</StatusIndicator.Label>
        </StatusIndicator>
      </div>
      {!option.in_policy && option.reasons.length > 0 && (
        <ul className={styles.reasons}>
          {option.reasons.map((reason) => (
            <li key={reason}>
              <BodyText size="small">{reason}</BodyText>
            </li>
          ))}
        </ul>
      )}
      <Card.Body>
        <div className={styles.legs}>
          <LegRow label="Out" leg={option.outbound} />
          {option.inbound && <LegRow label="Back" leg={option.inbound} />}
        </div>
      </Card.Body>
      <div className={styles.bottom}>
        <Heading size="large" as="p">
          {formatMoney(option.price)}
        </Heading>
        <div className={styles.fees}>
          <Subtext size="large">{feeLine('Refund', option.refundable, option.refund_fee)}</Subtext>
          <Subtext size="large">{feeLine('Change', option.changeable, option.change_fee)}</Subtext>
        </div>
        {pick && (
          <form action={pick.action}>
            <input type="hidden" name="pause_id" value={pick.pauseId} />
            <input type="hidden" name="offer_id" value={option.offer_id} />
            <SecondaryButton type="submit" disabled={busy}>
              Request approval
            </SecondaryButton>
          </form>
        )}
      </div>
    </Card>
  );
}
