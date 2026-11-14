import {PrimaryButton, SecondaryButton} from '@workday/canvas-kit-react/button';
import {Card} from '@workday/canvas-kit-react/card';
import {BodyText, Heading, Subtext} from '@workday/canvas-kit-react/text';
import {StatusIndicator} from '@workday/canvas-kit-preview-react/status-indicator';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import type {FlightLeg, FlightOffer, PolicyVerdict} from './types';

// Sample data in the shape the graph returns today (trip_workflow.py). Replaced by the live stream later.
const leg = (origin: string, destination: string, depart: string, arrive: string): FlightLeg => ({
  origin,
  destination,
  origin_country: 'CA',
  destination_country: 'CA',
  flight: 'ZZ6677',
  depart,
  arrive,
  stops: 0,
  cabin: 'economy',
  cabin_confirmed: true,
  fare_brand: 'Basic',
  duration: 'PT5H2M',
  segments: [],
});

const offer: FlightOffer = {
  offer_id: 'off_sample_1',
  vendor: 'duffel',
  airline: 'Duffel Airways',
  outbound: leg('YVR', 'YYZ', '2026-11-17T12:23:00', '2026-11-17T20:25:00'),
  inbound: leg('YYZ', 'YVR', '2026-11-20T14:42:00', '2026-11-20T16:44:00'),
  price: '253.99',
  currency: 'USD',
  refundable: true,
  changeable: true,
  refund_penalty: {amount: '40.00', currency: 'USD'},
  change_penalty: null,
  hold_terms: {
    requires_instant_payment: false,
    price_guarantee_expires_at: '2026-11-14T00:12:43Z',
    payment_required_by: '2026-11-15T00:12:43Z',
  },
  expires_at: '2026-11-11T23:30:00Z',
};

const verdict: PolicyVerdict = {
  offer_id: offer.offer_id,
  policy_id: 'DEFAULT',
  policy_effective_from: '2026-01-01',
  rules_fingerprint: 'sample',
  evaluated_on: '2026-11-11',
  in_policy: true,
  reasons: [],
  action: 'passive',
};

// Display only. Intl handles locale and currency; the amount stays a string everywhere else.
const formatMoney = (amount: string, currency: string) =>
  new Intl.NumberFormat(undefined, {style: 'currency', currency}).format(Number(amount));

const formatDeparture = (iso: string) =>
  new Intl.DateTimeFormat(undefined, {weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit'}).format(new Date(iso));

// Canvas Kit v16 deprecates style props (gap="s", margin="zero", ...). Styles are static classes
// built with createStyles from system tokens, and passed to components through the `cs` prop.
const styles = {
  page: createStyles({
    display: 'flex',
    justifyContent: 'center',
    padding: cssVar(system.padding.xl),
  }),
  card: createStyles({
    width: '100%',
    maxWidth: '40rem',
  }),
  // A row with its two ends pushed apart.
  row: createStyles({
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: cssVar(system.gap.md),
  }),
  stack: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.md),
  }),
  priceRow: createStyles({
    marginBlockStart: cssVar(system.gap.md),
  }),
  actions: createStyles({
    display: 'flex',
    gap: cssVar(system.gap.md),
  }),
  flush: createStyles({
    margin: 0,
  }),
};

function Leg({label, leg}: {label: string; leg: FlightLeg}) {
  return (
    <div className={styles.row}>
      <BodyText size="small" cs={styles.flush}>
        {label}: {leg.origin} to {leg.destination} · {leg.flight}
      </BodyText>
      <Subtext size="large" cs={styles.flush}>
        {formatDeparture(leg.depart)} · {leg.stops === 0 ? 'Nonstop' : `${leg.stops} stop${leg.stops > 1 ? 's' : ''}`}
      </Subtext>
    </div>
  );
}

export default function App() {
  return (
    <main className={styles.page}>
      <Card cs={styles.card}>
        <Card.Heading>
          <div className={styles.row}>
            <Heading size="small" as="h1" cs={styles.flush}>
              {offer.airline}
            </Heading>
            <StatusIndicator variant={verdict.in_policy ? 'positive' : 'caution'}>
              <StatusIndicator.Label>{verdict.in_policy ? 'In policy' : 'Needs approval'}</StatusIndicator.Label>
            </StatusIndicator>
          </div>
        </Card.Heading>
        <Card.Body>
          <div className={styles.stack}>
            <Leg label="Outbound" leg={offer.outbound} />
            {offer.inbound && <Leg label="Return" leg={offer.inbound} />}
            <div className={`${styles.row} ${styles.priceRow}`}>
              <Heading size="medium" as="p" cs={styles.flush}>
                {formatMoney(offer.price, offer.currency)}
              </Heading>
              <div className={styles.actions}>
                <SecondaryButton>Compare</SecondaryButton>
                <PrimaryButton>Select</PrimaryButton>
              </div>
            </div>
          </div>
        </Card.Body>
      </Card>
    </main>
  );
}
