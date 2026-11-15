import {ApiError} from '../api/client';
import {isMovedOn} from '../api/trips';
import type {ApprovalRecord, FlightOption, FlightOptionLeg, TripView} from '../api/types';
import {showsApproval, type TripStage} from './stage';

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

// Mirrors FlightLeg.carriers in domain_models.py (the API schema does not carry the property):
// marketing and operating carrier of each segment, sorted; no segments: the flight number's prefix.
function carriersOf(leg: OfferLeg): string[] {
  const codes = new Set<string>();
  for (const segment of leg.segments) {
    codes.add(segment.marketing_carrier);
    if (segment.operating_carrier) codes.add(segment.operating_carrier);
  }
  return codes.size > 0 ? [...codes].sort() : [leg.flight.slice(0, 2)];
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
  carriers: carriersOf(leg),
});

// After a pick the view carries no options; the chosen flight is the approval's own offer,
// shown with the ruling the approver was given (the snapshot's verdict). Display shape only.
// `satisfies` makes a new FlightOption field a build error here.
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
  } satisfies FlightOption;
}

// The offers on show: at an approval stage the view no longer carries them, so the flight is the
// approval's own. Any other stage shows the view's offers, even beside an older approval.
export function shownOptions(view: TripView, stage: TripStage): FlightOption[] {
  if (showsApproval(stage) && view.approval) return [optionFromApproval(view.approval)];
  return view.options;
}

export const MOVED_ON_NOTE = 'This trip moved on. Here is where it stands now.';

export interface ChooseFailure {
  refetch: boolean;
  message: string;
}

// What the screen does when a pick is refused or fails. The service's texts are shown as they are;
// only a trip that moved on or a refused offer (422) means the screen is stale.
export function chooseFailure(error: unknown): ChooseFailure {
  if (isMovedOn(error)) return {refetch: true, message: MOVED_ON_NOTE};
  if (error instanceof ApiError && error.detail) {
    return {refetch: error.status === 422, message: error.detail};
  }
  return {refetch: false, message: 'The request could not be sent. Try again.'};
}
