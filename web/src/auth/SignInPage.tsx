import {useEffect, useState} from 'react';
import {SecondaryButton} from '@workday/canvas-kit-react/button';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {BodyText, Heading} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import {useSession} from './session.tsx';

type Worker = {worker_id: string; name: string; job_title: string};

const styles = {
  page: createStyles({
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: cssVar(system.gap.md),
    padding: cssVar(system.padding.xl),
    maxWidth: '40rem',
    margin: '0 auto',
  }),
  list: createStyles({
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'stretch',
    gap: cssVar(system.gap.sm),
    width: '100%',
  }),
};

export function SignInPage() {
  const {signIn, endedReason} = useSession();
  const [workers, setWorkers] = useState<Worker[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // SHORTCUT: /dev/workers exists only on the Vite dev server (web/dev/signIn.ts). The real fix is
  // OIDC sign-in with Workday as the identity provider, with no worker picker.
  useEffect(() => {
    let cancelled = false;
    fetch('/dev/workers')
      .then(async (r) => {
        if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
        return (await r.json()) as Worker[];
      })
      .then((list) => !cancelled && setWorkers(list))
      .catch((e: unknown) => !cancelled && setError(String(e)));
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <main className={styles.page}>
      <Heading size="large" as="h1">
        Sign in
      </Heading>
      {endedReason === 'expired' && (
        <InformationHighlight variant="caution">
          <InformationHighlight.Icon />
          <InformationHighlight.Heading>Your session ended. Sign in again.</InformationHighlight.Heading>
        </InformationHighlight>
      )}
      <BodyText size="medium">Choose a worker to sign in as. Development only.</BodyText>
      {error && <BodyText size="medium">Could not load workers. {error}</BodyText>}
      <div className={styles.list}>
        {workers?.map((w) => (
          <SecondaryButton
            key={w.worker_id}
            onClick={() => signIn(w.worker_id).catch((e: unknown) => setError(String(e)))}
          >
            {w.name}, {w.job_title}
          </SecondaryButton>
        ))}
      </div>
    </main>
  );
}
