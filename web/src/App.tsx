import {PrimaryButton, SecondaryButton} from '@workday/canvas-kit-react/button';
import {Card} from '@workday/canvas-kit-react/card';
import {Flex} from '@workday/canvas-kit-react/layout';
import {StatusIndicator, StatusIndicatorType} from '@workday/canvas-kit-react/status-indicator';
import {BodyText, Heading, Subtext} from '@workday/canvas-kit-react/text';

import type {FlightLeg, FlightOffer, PolicyVerdict} from './types';

// Sample data in the shape the graph returns today (day2.py). Replaced by the live stream later.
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
  rules_hash: 'sample',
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

function Leg({label, leg}: {label: string; leg: FlightLeg}) {
  return (
    <Flex justifyContent="space-between" gap="s">
      <BodyText size="small" margin="zero">
        {label}: {leg.origin} to {leg.destination} · {leg.flight}
      </BodyText>
      <Subtext size="large" margin="zero">
        {formatDeparture(leg.depart)} · {leg.stops === 0 ? 'Nonstop' : `${leg.stops} stop${leg.stops > 1 ? 's' : ''}`}
      </Subtext>
    </Flex>
  );
}

export default function App() {
  return (
    <Flex as="main" justifyContent="center" padding="l">
      <Card maxWidth={640} width="100%">
        <Card.Heading>
          <Flex justifyContent="space-between" alignItems="center" gap="s">
            <Heading size="small" as="h1" margin="zero">
              {offer.airline}
            </Heading>
            <StatusIndicator
              type={verdict.in_policy ? StatusIndicatorType.Green : StatusIndicatorType.Orange}
              label={verdict.in_policy ? 'In policy' : 'Needs approval'}
            />
          </Flex>
        </Card.Heading>
        <Card.Body>
          <Flex flexDirection="column" gap="s">
            <Leg label="Outbound" leg={offer.outbound} />
            {offer.inbound && <Leg label="Return" leg={offer.inbound} />}
            <Flex justifyContent="space-between" alignItems="center" gap="s" marginTop="s">
              <Heading size="medium" as="p" margin="zero">
                {formatMoney(offer.price, offer.currency)}
              </Heading>
              <Flex gap="s">
                <SecondaryButton>Compare</SecondaryButton>
                <PrimaryButton>Select</PrimaryButton>
              </Flex>
            </Flex>
          </Flex>
        </Card.Body>
      </Card>
    </Flex>
  );
}
