import {useFormStatus} from 'react-dom';
import {TertiaryButton} from '@workday/canvas-kit-react/button';
import {Heading} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import type {FlightOption} from '../api/types';
import {OfferCard} from './OfferCard.tsx';

const styles = {
  list: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.md),
  }),
  none: createStyles({alignSelf: 'flex-start'}),
};

function NoneButton({disabled}: {disabled: boolean}) {
  const {pending} = useFormStatus();
  return (
    <TertiaryButton type="submit" disabled={disabled || pending}>
      None of these
    </TertiaryButton>
  );
}

interface OfferListProps {
  options: FlightOption[];
  // The viewer is choosing now (stage pick and owner). `onChoose(null)` is "None of these".
  onChoose?: (offerId: string | null) => Promise<void>;
  busy?: boolean;
}

export function OfferList({options, onChoose, busy = false}: OfferListProps) {
  if (options.length === 0) return null;
  return (
    <section className={styles.list} aria-labelledby={onChoose ? 'choose-flight' : undefined} aria-label={onChoose ? undefined : 'Flights'}>
      {onChoose && (
        <Heading size="medium" as="h2" id="choose-flight">
          Choose a flight
        </Heading>
      )}
      {options.map((option) => (
        <OfferCard key={option.offer_id} option={option} onRequest={onChoose} busy={busy} />
      ))}
      {onChoose && (
        <form className={styles.none} action={() => onChoose(null)}>
          <NoneButton disabled={busy} />
        </form>
      )}
    </section>
  );
}
