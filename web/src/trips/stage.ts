import type {ApprovalRecord, TripView} from '../api/types';
import {formatDay, formatInstant, joinNames, type InstantOptions} from '../format';

export type TripStage =
  | 'busy'
  | 'failed'
  | 'pick'
  | 'approval_pending'
  | 'approved'
  | 'rejected'
  | 'expired'
  | 'cancelled'
  | 'conversation';

// The one place the screen's state is derived. Precedence: busy, failed, pick, approval pending,
// then the latest approval's status, else conversation. waiting_for absent and null both mean none.
export function tripStage(view: TripView): TripStage {
  if (view.busy) return 'busy';
  if (view.failed) return 'failed';
  if (view.waiting_for === 'pick') return 'pick';
  if (view.waiting_for === 'approval') return 'approval_pending';
  switch (view.approval?.request.status) {
    case 'approved':
    case 'consumed': // cannot happen yet (no booking); an approved trip that was booked stays approved
      return 'approved';
    case 'rejected':
      return 'rejected';
    case 'expired':
      return 'expired';
    case 'cancelled':
      return 'cancelled';
    default:
      return 'conversation';
  }
}

// The approval (its status and its offer) is shown only at the stages that are about it: an older
// approval, cancelled when the traveler spoke again, stays in the view but is not the trip's state.
export function showsApproval(stage: TripStage): boolean {
  switch (stage) {
    case 'approval_pending':
    case 'approved':
    case 'rejected':
    case 'expired':
    case 'cancelled':
      return true;
    case 'busy':
    case 'failed':
    case 'pick':
    case 'conversation':
      return false;
  }
}

export function isOwner(view: TripView, workerId: string): boolean {
  return view.owner_id === workerId;
}

export type ApprovalLabel = {
  status: 'In progress' | 'Approved' | 'Canceled';
  detail: string;
  variant: 'info' | 'positive' | 'neutral' | 'caution';
};

const nameOf = (id: string, names: Record<string, string>) => names[id] ?? id;

const withComment = (sentence: string, comment: string | null | undefined) =>
  comment ? `${sentence}. ${comment}` : sentence;

// Workday's Spend Authorization words for the store's statuses.
export function approvalLabel(
  approval: ApprovalRecord,
  names: Record<string, string>,
  options: InstantOptions = {},
): ApprovalLabel {
  const {request, decision} = approval;
  const decider = () => nameOf(decision?.approver_id ?? request.approver_ids[0] ?? '', names);
  switch (request.status) {
    case 'pending':
      return {
        status: 'In progress',
        detail: `Waiting on ${joinNames(request.approver_ids.map((id) => nameOf(id, names)))}, respond by ${formatInstant(request.respond_by, options)}`,
        variant: 'info',
      };
    case 'approved':
      return {
        status: 'Approved',
        detail: withComment(
          decision ? `Approved by ${decider()} on ${formatDay(decision.decided_at, options)}` : `Approved by ${decider()}`,
          decision?.comment,
        ),
        variant: 'positive',
      };
    case 'consumed':
      // Cannot happen yet: nothing books. Shown as approved so the screen never breaks.
      return {status: 'Approved', detail: 'Booked', variant: 'positive'};
    case 'rejected':
      return {
        status: 'Canceled',
        detail: withComment(`Denied by ${decider()}`, decision?.comment),
        variant: 'caution',
      };
    case 'expired':
      return {
        status: 'Canceled',
        detail: `No answer by ${formatInstant(request.respond_by, options)}`,
        variant: 'neutral',
      };
    case 'cancelled':
      return {
        status: 'Canceled',
        detail: 'The traveler sent a new message, so the request was canceled',
        variant: 'neutral',
      };
  }
}

// One line under the trip heading: what happens next.
export function nextStepLine(stage: TripStage, view: TripView, options: InstantOptions = {}): string | null {
  const names = view.names ?? {};
  switch (stage) {
    case 'pick':
      return 'Choose a flight to request approval';
    default:
      return showsApproval(stage) && view.approval ? approvalLabel(view.approval, names, options).detail : null;
  }
}
