import type {ReactNode} from 'react';
import {Navigate, Route, Routes} from 'react-router';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import {SignInPage} from './auth/SignInPage.tsx';
import {useSession} from './auth/session.tsx';
import {PageHeader} from './layout/PageHeader.tsx';
import {ScreenBoundary} from './layout/ScreenBoundary.tsx';
import {TripListPage} from './trips/TripListPage.tsx';
import {TripPagePlaceholder} from './trips/TripPagePlaceholder.tsx';

const styles = {
  main: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.lg),
    padding: cssVar(system.padding.xl),
    maxWidth: '72rem',
    margin: '0 auto',
  }),
};

// Every screen but sign-in needs a session; without one the visitor goes to /sign-in.
function Frame({children}: {children: ReactNode}) {
  const {session} = useSession();
  if (!session) return <Navigate to="/sign-in" replace />;
  return (
    <>
      <PageHeader />
      <main className={styles.main}>
        <ScreenBoundary>{children}</ScreenBoundary>
      </main>
    </>
  );
}

export default function App() {
  const {session} = useSession();
  return (
    <Routes>
      <Route path="/sign-in" element={session ? <Navigate to="/" replace /> : <SignInPage />} />
      <Route
        path="/"
        element={
          <Frame>
            <TripListPage />
          </Frame>
        }
      />
      <Route
        path="/trips/:tripId"
        element={
          <Frame>
            <TripPagePlaceholder />
          </Frame>
        }
      />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
