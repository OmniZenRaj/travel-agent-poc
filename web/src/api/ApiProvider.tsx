import {createContext, useContext, useMemo, type ReactNode} from 'react';
import {useQueryClient} from '@tanstack/react-query';
import type {Client} from 'openapi-fetch';

import {useSession} from '../auth/session.tsx';
import {API_BASE_URL, createApiClient} from './client';
import type {paths} from './schema';

const ApiContext = createContext<Client<paths> | null>(null);

// One client per session: a new token (sign-in) builds a new client; a 401 ends the session
// and drops everything cached for the old worker.
export function ApiProvider({children}: {children: ReactNode}) {
  const {session, signOut} = useSession();
  const queryClient = useQueryClient();
  const token = session?.token ?? null;
  const client = useMemo(
    () =>
      createApiClient({
        baseUrl: API_BASE_URL,
        getToken: () => token,
        onUnauthorized: () => {
          signOut('expired');
          queryClient.clear();
        },
      }),
    [token, signOut, queryClient],
  );
  return <ApiContext.Provider value={client}>{children}</ApiContext.Provider>;
}

export function useApi(): Client<paths> {
  const client = useContext(ApiContext);
  if (!client) throw new Error('useApi must be used inside ApiProvider');
  return client;
}
