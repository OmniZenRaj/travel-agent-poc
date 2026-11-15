import {describe, expect, it} from 'vitest';
import type {ApprovalRecord} from '../api/types';
import {formatStops, optionFromApproval} from './offers';

describe('formatStops', () => {
  it('words the count', () => {
    expect(formatStops(0)).toBe('Nonstop');
    expect(formatStops(1)).toBe('1 stop');
    expect(formatStops(2)).toBe('2 stops');
  });
});

describe('optionFromApproval', () => {
  const leg = {origin: 'YVR', destination: 'YYZ', depart: '2026-11-24T12:23:00', arrive: null, stops: 0, duration: 'PT4H', cabin: 'economy', cabin_confirmed: true};
  const approval = {
    offer: {offer_id: 'o1', airline: 'Air Canada', price: '253.99', currency: 'CAD', outbound: leg, inbound: null, refund_penalty: {amount: '40', currency: 'CAD'}},
    snapshot: {verdict: {in_policy: false, reasons: ['Over the cap']}},
  } as unknown as ApprovalRecord;

  it('keeps the price as the decimal string and the verdict the approver saw', () => {
    const option = optionFromApproval(approval);
    expect(option.price).toEqual({amount: '253.99', currency: 'CAD'});
    expect(option.in_policy).toBe(false);
    expect(option.reasons).toEqual(['Over the cap']);
    expect(option.refund_fee).toEqual({amount: '40', currency: 'CAD'});
    expect(option.change_fee).toBeNull();
    expect(option.inbound).toBeNull();
  });
});
