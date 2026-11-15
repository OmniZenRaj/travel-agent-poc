import {describe, expect, it} from 'vitest';
import {ApiError} from '../api/client';
import type {ApprovalRecord, FlightOption, TripView} from '../api/types';
import {MOVED_ON_NOTE, chooseFailure, formatStops, optionFromApproval, shownOptions} from './offers';

describe('formatStops', () => {
  it('words the count', () => {
    expect(formatStops(0)).toBe('Nonstop');
    expect(formatStops(1)).toBe('1 stop');
    expect(formatStops(2)).toBe('2 stops');
  });
});

const leg: ApprovalRecord['offer']['outbound'] = {
  origin: 'YVR',
  destination: 'YYZ',
  depart: '2026-11-24T12:23:00',
  arrive: null,
  stops: 0,
  duration: 'PT4H',
  cabin: 'economy',
  cabin_confirmed: true,
  flight: 'AC123',
  segments: [
    {
      origin: 'YVR',
      destination: 'YYZ',
      depart: '2026-11-24T12:23:00',
      arrive: '2026-11-24T20:00:00',
      cabin: 'economy',
      flight_number: 'AC123',
      marketing_carrier: 'AC',
      operating_carrier: 'QK',
      baggage: [],
    },
  ],
};

const approval: ApprovalRecord = {
  tenant_id: 't',
  offer: {
    offer_id: 'o1',
    airline: 'Air Canada',
    price: '253.99',
    currency: 'CAD',
    vendor: 'duffel',
    expires_at: '2026-11-20T00:00:00Z',
    outbound: leg,
    inbound: null,
    refund_penalty: {amount: '40', currency: 'CAD'},
  },
  request: {
    action: 'pre_booking',
    approver_ids: ['W-2'],
    request_id: 'r1',
    requested_at: '2026-11-15T00:00:00Z',
    respond_by: '2026-11-16T00:00:00Z',
    snapshot_id: 's1',
    status: 'pending',
    tenant_id: 't',
    traveler_id: 'W-1',
  },
  snapshot: {
    expires_at: '2026-11-20T00:00:00Z',
    offer_fingerprint: 'f',
    offer_id: 'o1',
    snapshot_id: 's1',
    tenant_id: 't',
    total: {amount: '253.99', currency: 'CAD'},
    trip_id: 'trip',
    verdict: {
      action: 'soft',
      evaluated_on: '2026-11-15',
      in_policy: false,
      offer_id: 'o1',
      policy_effective_from: '2026-01-01',
      policy_id: 'p',
      reasons: ['Over the cap'],
      rules_fingerprint: 'x',
    },
  },
};

describe('optionFromApproval', () => {
  it('keeps the price as the decimal string and the verdict the approver saw', () => {
    const option = optionFromApproval(approval);
    expect(option.price).toEqual({amount: '253.99', currency: 'CAD'});
    expect(option.in_policy).toBe(false);
    expect(option.reasons).toEqual(['Over the cap']);
    expect(option.refund_fee).toEqual({amount: '40', currency: 'CAD'});
    expect(option.change_fee).toBeNull();
    expect(option.inbound).toBeNull();
  });

  it('lists the carriers the way the service does', () => {
    expect(optionFromApproval(approval).outbound.carriers).toEqual(['AC', 'QK']);
    const bare = {...approval, offer: {...approval.offer, outbound: {...leg, segments: []}}};
    expect(optionFromApproval(bare).outbound.carriers).toEqual(['AC']);
  });
});

describe('chooseFailure', () => {
  it('says the trip moved on and refetches for the service\'s 409', () => {
    expect(chooseFailure(new ApiError(409, 'The trip is not waiting for an answer'))).toEqual({
      refetch: true,
      message: MOVED_ON_NOTE,
    });
  });

  it('shows the service\'s reason for a 422 and refetches', () => {
    expect(chooseFailure(new ApiError(422, 'That offer is not on the list'))).toEqual({
      refetch: true,
      message: 'That offer is not on the list',
    });
  });

  it('shows the service\'s text for a busy 409 and a 503, without refetching', () => {
    expect(chooseFailure(new ApiError(409, 'The trip is busy'))).toEqual({refetch: false, message: 'The trip is busy'});
    expect(chooseFailure(new ApiError(503, 'The travel agent is not available'))).toEqual({
      refetch: false,
      message: 'The travel agent is not available',
    });
  });

  it('is generic for a 422 without text, a 500 without text and a non-API error', () => {
    const generic = {refetch: false, message: 'The request could not be sent. Try again.'};
    expect(chooseFailure(new ApiError(422, null))).toEqual(generic);
    expect(chooseFailure(new ApiError(500, null))).toEqual(generic);
    expect(chooseFailure(new TypeError('network'))).toEqual(generic);
  });
});

describe('shownOptions', () => {
  const fresh = [{offer_id: 'new-1'}, {offer_id: 'new-2'}] as FlightOption[];
  const withApproval = (status: ApprovalRecord['request']['status']) =>
    ({options: fresh, approval: {...approval, request: {...approval.request, status}}}) as unknown as TripView;
  const ids = (options: FlightOption[]) => options.map((o) => o.offer_id);

  it.each(['approval_pending', 'approved', 'rejected', 'expired', 'cancelled'] as const)(
    'shows the approval\'s offer at stage %s',
    (stage) => {
      expect(ids(shownOptions(withApproval('pending'), stage))).toEqual(['o1']);
    },
  );

  it('shows the new offers when an old cancelled approval sits beside a new pick', () => {
    expect(ids(shownOptions(withApproval('cancelled'), 'pick'))).toEqual(['new-1', 'new-2']);
  });

  it('does not show the old approval\'s offer while a new search is running', () => {
    expect(ids(shownOptions(withApproval('approved'), 'busy'))).toEqual(['new-1', 'new-2']);
    expect(ids(shownOptions({...withApproval('approved'), options: []}, 'busy'))).toEqual([]);
  });

  it('shows the view\'s offers when there is no approval', () => {
    expect(ids(shownOptions({options: fresh, approval: null} as unknown as TripView, 'pick'))).toEqual(['new-1', 'new-2']);
  });
});
