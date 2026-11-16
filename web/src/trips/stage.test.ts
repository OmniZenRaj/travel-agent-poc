import {describe, expect, it} from 'vitest';
import type {ApprovalRecord, TripView} from '../api/types';
import {approvalLabel, isOwner, nextStepLine, showsApproval, tripStage} from './stage';

type Status = ApprovalRecord['request']['status'];

function approval(status: Status, extra: Partial<ApprovalRecord> = {}, approverIds = ['W-2']): ApprovalRecord {
  return {
    request: {status, approver_ids: approverIds, respond_by: '2026-11-18T00:00:00Z'},
    decision: null,
    ...extra,
  } as unknown as ApprovalRecord;
}

function view(extra: Partial<TripView> = {}): TripView {
  return {
    trip_id: 't1',
    owner_id: 'W-1',
    busy: false,
    failed: false,
    names: {'W-1': 'Sam Okafor', 'W-2': 'Priya Nair', 'W-3': 'Ann Lee', 'W-4': 'Bo Chen'},
    ...extra,
  } as unknown as TripView;
}

// A fixed UTC-8 zone, so the expected times do not depend on the machine's time zone data:
// America/Vancouver went to permanent UTC-7 on 2026-11-01 (tz 2026b), and older data disagrees.
const opts = {locale: 'en-US', timeZone: 'Etc/GMT+8', now: new Date('2026-11-16T20:00:00Z')};

describe('tripStage', () => {
  it('is conversation with nothing going on', () => {
    expect(tripStage(view())).toBe('conversation');
    expect(tripStage(view({waiting_for: null, approval: null}))).toBe('conversation');
  });
  it('busy wins, even with a pending approval', () => {
    expect(tripStage(view({busy: true, waiting_for: 'approval', approval: approval('pending')}))).toBe('busy');
  });
  it('failed beats waiting', () => {
    expect(tripStage(view({failed: true, waiting_for: 'pick'}))).toBe('failed');
  });
  it('busy beats failed', () => {
    expect(tripStage(view({busy: true, failed: true}))).toBe('busy');
  });
  it('pick', () => {
    expect(tripStage(view({waiting_for: 'pick'}))).toBe('pick');
  });
  it('approved approval, then waiting for a new pick, is pick', () => {
    expect(tripStage(view({waiting_for: 'pick', approval: approval('approved')}))).toBe('pick');
  });
  it('approval pending', () => {
    expect(tripStage(view({waiting_for: 'approval', approval: approval('pending')}))).toBe('approval_pending');
  });
  it.each([
    ['approved', 'approved'],
    ['rejected', 'rejected'],
    ['expired', 'expired'],
    ['cancelled', 'cancelled'],
    ['consumed', 'approved'],
  ] as const)('latest approval %s gives %s', (status, stage) => {
    expect(tripStage(view({approval: approval(status)}))).toBe(stage);
  });
  it('a pending approval the graph is not waiting on is conversation', () => {
    expect(tripStage(view({approval: approval('pending')}))).toBe('conversation');
  });
});

describe('isOwner', () => {
  it('compares the owner id', () => {
    expect(isOwner(view(), 'W-1')).toBe(true);
    expect(isOwner(view(), 'W-2')).toBe(false);
  });
});

describe('approvalLabel', () => {
  it('pending is In progress', () => {
    expect(approvalLabel(approval('pending'), view().names!, opts)).toEqual({
      status: 'In progress',
      detail: 'Waiting on Priya Nair, respond by Nov 17, 4:00 PM',
      variant: 'info',
    });
  });
  it('pending joins several approvers and falls back to the id', () => {
    const a = approval('pending', {}, ['W-2', 'W-3', 'W-9']);
    expect(approvalLabel(a, view().names!, opts).detail).toBe(
      'Waiting on Priya Nair, Ann Lee and W-9, respond by Nov 17, 4:00 PM',
    );
  });
  it('approved names the approver and date, and the comment', () => {
    const a = approval('approved', {
      decision: {approver_id: 'W-2', approved: true, comment: 'Fine by me', decided_at: '2026-11-16T22:00:00Z'},
    } as Partial<ApprovalRecord>);
    expect(approvalLabel(a, view().names!, opts)).toEqual({
      status: 'Approved',
      detail: 'Approved by Priya Nair on Nov 16. Fine by me',
      variant: 'positive',
    });
  });
  it('approved without a comment has none', () => {
    const a = approval('approved', {
      decision: {approver_id: 'W-2', approved: true, comment: null, decided_at: '2026-11-16T22:00:00Z'},
    } as Partial<ApprovalRecord>);
    expect(approvalLabel(a, view().names!, opts).detail).toBe('Approved by Priya Nair on Nov 16');
  });
  it('rejected is Canceled, Denied by, caution', () => {
    const a = approval('rejected', {
      decision: {approver_id: 'W-2', approved: false, comment: 'Too dear', decided_at: '2026-11-16T22:00:00Z'},
    } as Partial<ApprovalRecord>);
    expect(approvalLabel(a, view().names!, opts)).toEqual({
      status: 'Canceled',
      detail: 'Denied by Priya Nair. Too dear',
      variant: 'caution',
    });
  });
  it('expired', () => {
    expect(approvalLabel(approval('expired'), view().names!, opts)).toEqual({
      status: 'Canceled',
      detail: 'No answer by Nov 17, 4:00 PM',
      variant: 'neutral',
    });
  });
  it('cancelled', () => {
    expect(approvalLabel(approval('cancelled'), view().names!, opts)).toEqual({
      status: 'Canceled',
      detail: 'The traveler sent a new message, so the request was canceled',
      variant: 'neutral',
    });
  });
  it('consumed is shown as Approved and does not throw', () => {
    expect(approvalLabel(approval('consumed'), view().names!, opts)).toEqual({
      status: 'Approved',
      detail: 'Booked',
      variant: 'positive',
    });
  });
});

describe('nextStepLine', () => {
  it('pick', () => {
    expect(nextStepLine('pick', view())).toBe('Choose a flight to request approval');
  });
  it('pending names the approver and time', () => {
    const v = view({waiting_for: 'approval', approval: approval('pending')});
    expect(nextStepLine('approval_pending', v, opts)).toBe('Waiting on Priya Nair, respond by Nov 17, 4:00 PM');
  });
  it('has nothing to say for busy, failed or conversation', () => {
    for (const s of ['busy', 'failed', 'conversation'] as const) expect(nextStepLine(s, view())).toBeNull();
  });
  it('is null when a decided stage has no approval record', () => {
    expect(nextStepLine('approved', view())).toBeNull();
  });
});

describe('showsApproval', () => {
  it.each(['approval_pending', 'approved', 'rejected', 'expired', 'cancelled'] as const)('is true at %s', (stage) => {
    expect(showsApproval(stage)).toBe(true);
  });
  it.each(['busy', 'failed', 'pick', 'conversation'] as const)('is false at %s', (stage) => {
    expect(showsApproval(stage)).toBe(false);
  });
});
