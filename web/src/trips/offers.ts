import type {ApprovalRecord, FlightOption, FlightOptionLeg} from '../api/types';

type OfferLeg = ApprovalRecord['offer']['outbound'];

export const CABIN_LABELS: Record<FlightOptionLeg['cabin'], string> = {
  economy: 'Economy',
  premium_economy: 'Premium economy',
  business: 'Business',
  first: 'First',
};

export function formatStops(stops: number): string {
  if (stops <= 0) return 'Nonstop';
  return stops === 1 ? '1 stop' : `${stops} stops`;
}

const legFrom = (leg: OfferLeg): FlightOptionLeg => ({
  origin: leg.origin,
  destination: leg.destination,
  depart: leg.depart,
  arrive: leg.arrive ?? null,
  stops: leg.stops,
  duration: leg.duration,
  cabin: leg.cabin,
  cabin_confirmed: leg.cabin_confirmed,
  carriers: [],
});

// After a pick the view carries no options; the chosen flight is the approval's own offer,
// shown with the ruling the approver was given (the snapshot's verdict). Display shape only.
export function optionFromApproval(approval: ApprovalRecord): FlightOption {
  const {offer, snapshot} = approval;
  return {
    offer_id: offer.offer_id,
    airline: offer.airline,
    price: {amount: offer.price, currency: offer.currency},
    outbound: legFrom(offer.outbound),
    inbound: offer.inbound ? legFrom(offer.inbound) : null,
    refundable: offer.refundable ?? null,
    changeable: offer.changeable ?? null,
    refund_fee: offer.refund_penalty ?? null,
    change_fee: offer.change_penalty ?? null,
    in_policy: snapshot.verdict.in_policy,
    reasons: snapshot.verdict.reasons,
  } as FlightOption;
}
