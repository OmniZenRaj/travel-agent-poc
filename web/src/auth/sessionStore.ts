export type Session = {token: string; workerId: string};
export type EndedReason = 'expired';

const SESSION_KEY = 'travel.session';
const ENDED_KEY = 'travel.session.ended';

// Storage can be missing or throw (private window, blocked site data): every access is guarded,
// and a failure reads as "no session".

export function readSession(storage: Storage | null): Session | null {
  try {
    const raw = storage?.getItem(SESSION_KEY);
    if (!raw) return null;
    const value: unknown = JSON.parse(raw);
    if (
      typeof value === 'object' &&
      value !== null &&
      'token' in value &&
      'workerId' in value &&
      typeof value.token === 'string' &&
      typeof value.workerId === 'string'
    ) {
      return {token: value.token, workerId: value.workerId};
    }
    return null;
  } catch {
    return null;
  }
}

export function writeSession(storage: Storage | null, session: Session): void {
  try {
    storage?.setItem(SESSION_KEY, JSON.stringify(session));
    storage?.removeItem(ENDED_KEY);
  } catch {
    // The session still lives in React state for this page.
  }
}

export function clearSession(storage: Storage | null, reason?: EndedReason): void {
  try {
    storage?.removeItem(SESSION_KEY);
    if (reason) storage?.setItem(ENDED_KEY, reason);
    else storage?.removeItem(ENDED_KEY);
  } catch {
    // Nothing more to do.
  }
}

export function readEndedReason(storage: Storage | null): EndedReason | null {
  try {
    return storage?.getItem(ENDED_KEY) === 'expired' ? 'expired' : null;
  } catch {
    return null;
  }
}
