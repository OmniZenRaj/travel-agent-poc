import {createContext, useCallback, useContext, useMemo, useState, type ReactNode} from 'react';

import {
  clearSession,
  readEndedReason,
  readSession,
  writeSession,
  type EndedReason,
  type Session,
} from './sessionStore.ts';

export type {Session} from './sessionStore.ts';

type SessionApi = {
  session: Session | null;
  signIn(workerId: string): Promise<void>;
  signOut(reason?: EndedReason): void;
  endedReason: EndedReason | null;
};

const SessionContext = createContext<SessionApi | null>(null);

function tabStorage(): Storage | null {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

export function SessionProvider({children}: {children: ReactNode}) {
  const [session, setSession] = useState<Session | null>(() => readSession(tabStorage()));
  const [endedReason, setEndedReason] = useState<EndedReason | null>(() =>
    readEndedReason(tabStorage()),
  );

  // SHORTCUT: /dev/token exists only on the Vite dev server (web/dev/signIn.ts); a production build
  // has no sign-in. The real fix is OIDC sign-in with Workday as the identity provider.
  const signIn = useCallback(async (workerId: string) => {
    const response = await fetch('/dev/token', {
      method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({worker_id: workerId}),
    });
    if (!response.ok) throw new Error(`Sign-in failed (${response.status}): ${await response.text()}`);
    const {token} = (await response.json()) as {token: string};
    const next = {token, workerId};
    writeSession(tabStorage(), next);
    setSession(next);
    setEndedReason(null);
  }, []);

  const signOut = useCallback((reason?: EndedReason) => {
    clearSession(tabStorage(), reason);
    setSession(null);
    setEndedReason(reason ?? null);
  }, []);

  const value = useMemo(
    () => ({session, signIn, signOut, endedReason}),
    [session, signIn, signOut, endedReason],
  );
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession(): SessionApi {
  const value = useContext(SessionContext);
  if (!value) throw new Error('useSession must be used inside SessionProvider');
  return value;
}
