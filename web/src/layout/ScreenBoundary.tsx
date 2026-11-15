import {Suspense, type ReactNode} from 'react';
import {QueryErrorResetBoundary} from '@tanstack/react-query';
import {ErrorBoundary} from 'react-error-boundary';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {Skeleton} from '@workday/canvas-kit-react/skeleton';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import {ApiError} from '../api/client';

const styles = {
  loading: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.md),
  }),
};

function Loading() {
  return (
    <div className={styles.loading} aria-busy="true">
      <Skeleton.Header />
      <Skeleton.Text />
    </div>
  );
}

// Loading, failure and retry for one screen. A thrown ApiError shows the service's reason.
export function ScreenBoundary({children}: {children: ReactNode}) {
  return (
    <QueryErrorResetBoundary>
      {({reset}) => (
        <ErrorBoundary
          onReset={reset}
          fallbackRender={({error, resetErrorBoundary}) => (
            <InformationHighlight variant="critical">
              <InformationHighlight.Icon />
              <InformationHighlight.Heading>
                {error instanceof ApiError && error.detail ? error.detail : 'This page could not be loaded'}
              </InformationHighlight.Heading>
              <InformationHighlight.Body>
                <InformationHighlight.Link
                  as="button"
                  type="button"
                  onClick={() => resetErrorBoundary()}
                >
                  Try again
                </InformationHighlight.Link>
              </InformationHighlight.Body>
            </InformationHighlight>
          )}
        >
          <Suspense fallback={<Loading />}>{children}</Suspense>
        </ErrorBoundary>
      )}
    </QueryErrorResetBoundary>
  );
}
