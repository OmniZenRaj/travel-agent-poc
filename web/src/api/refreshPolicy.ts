// How fresh each kind of server data must be: one table, read by every query.
// Workday-style: a screen shows a snapshot from when it loaded, refreshed by your own actions,
// by a "check" button, or by polling while the agent is working. Never on window focus.
// SHORTCUT: constants in the client. Real fix: the trip service serves this from tenant config
// (effective-dated, like the travel policy), with a per-user choice inside tenant bounds and a
// server-side floor on how often a client may ask (docs/PARKING_LOT.md).

const MINUTE = 60_000;

type DataKind = 'me' | 'tripList' | 'tripDetail';

interface Freshness {
  staleMs: number; // how long data counts as fresh: no refetch at all in that time
  refetchOnFocus: boolean; // refetch stale data when the tab regains focus
}

const DEFAULT: Freshness = {staleMs: 5 * MINUTE, refetchOnFocus: false};

const POLICY: Record<DataKind, Partial<Freshness>> = {
  me: {staleMs: Infinity}, // who is signed in does not change during a session
  tripList: {}, // your own changes refresh it at once (applyView invalidates it)
  tripDetail: {}, // polled while the agent works; see POLL_WHILE_BUSY_MS
};

// An agent run takes 10 to 30 s; the trip is checked this often until it is done.
export const POLL_WHILE_BUSY_MS = 2000;

const asQueryOptions = (f: Freshness) => ({staleTime: f.staleMs, refetchOnWindowFocus: f.refetchOnFocus});

export const defaultFreshness = () => asQueryOptions(DEFAULT);

export const freshness = (kind: DataKind) => asQueryOptions({...DEFAULT, ...POLICY[kind]});
