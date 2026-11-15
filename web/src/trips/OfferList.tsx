import {TertiaryButton} from '@workday/canvas-kit-react/button';
import {Heading} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import type {FlightOption} from '../api/types';
import {OfferCard, type Pick} from './OfferCard.tsx';

const styles = {
  list: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.md),
  }),
  none: createStyles({alignSelf: 'flex-start'}),
};

interface OfferListProps {
  options: FlightOption[];
  // The viewer is choosing now (stage pick and owner). A form without an offer id is "None of these".
  pick?: Pick;
  // A pick is in flight: every button is off.
  busy?: boolean;
}

export function OfferList({options, pick, busy = false}: OfferListProps) {
  if (options.length === 0) return null;
  return (
    <section className={styles.list} aria-labelledby={pick ? 'choose-flight' : undefined} aria-label={pick ? undefined : 'Flights'}>
      {pick && (
        <Heading size="medium" as="h2" id="choose-flight">
          Choose a flight
        </Heading>
      )}
      {options.map((option) => (
        <OfferCard key={option.offer_id} option={option} pick={pick} busy={busy} />
      ))}
      {pick && (
        <form className={styles.none} action={pick.action}>
          <input type="hidden" name="pause_id" value={pick.pauseId} />
          <TertiaryButton type="submit" disabled={busy}>
            None of these
          </TertiaryButton>
        </form>
      )}
    </section>
  );
}
