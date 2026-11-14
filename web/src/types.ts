// SHORTCUT: hand-written mirror of the Pydantic models in domain_models.py.
// Real fix: generate these from the API's OpenAPI schema so Python and TypeScript cannot drift.

export type CabinClass = 'economy' | 'premium_economy' | 'business' | 'first';

export interface Baggage {
  kind: 'checked' | 'carry_on';
  quantity: number;
}

export interface Money {
  amount: string; // Decimal as a string
  currency: string;
}

// What the vendor offers if we hold the booking instead of paying now.
export interface HoldTerms {
  requires_instant_payment: boolean;
  price_guarantee_expires_at: string | null; // instant; null = price not guaranteed
  payment_required_by: string | null; // instant
}

export interface FlightSegment {
  origin: string;
  destination: string;
  marketing_carrier: string;
  operating_carrier: string | null;
  flight_number: string;
  depart: string; // local wall-clock time at the origin
  arrive: string; // local wall-clock time at the destination
  cabin: CabinClass;
  aircraft: string | null;
  seat: string | null;
  baggage: Baggage[];
}

export interface FlightLeg {
  origin: string;
  destination: string;
  origin_country: string | null;
  destination_country: string | null;
  flight: string;
  depart: string; // local wall-clock time at the origin; no timezone
  arrive: string | null;
  stops: number;
  cabin: CabinClass; // highest cabin on any segment
  cabin_confirmed: boolean; // false when the vendor did not state the cabin
  fare_brand: string | null;
  duration: string; // ISO 8601 duration, e.g. PT5H2M
  segments: FlightSegment[];
}

export interface FlightOffer {
  offer_id: string;
  vendor: string;
  airline: string;
  outbound: FlightLeg;
  inbound: FlightLeg | null;
  price: string; // Decimal travels as a string; never parse to float for arithmetic
  currency: string;
  refundable: boolean | null;
  changeable: boolean | null;
  refund_penalty: Money | null;
  change_penalty: Money | null;
  hold_terms: HoldTerms | null;
  expires_at: string; // ISO 8601 instant with timezone
}

export type ApprovalAction = 'none' | 'passive' | 'soft' | 'hard' | 'pre_booking' | 'block';

export interface PolicyVerdict {
  offer_id: string;
  policy_id: string;
  policy_effective_from: string; // date
  rules_fingerprint: string;
  evaluated_on: string; // date
  in_policy: boolean;
  reasons: string[];
  action: ApprovalAction;
}
