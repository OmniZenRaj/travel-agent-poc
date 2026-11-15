import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import {QueryClient, QueryClientProvider} from '@tanstack/react-query';
import {ReactQueryDevtools} from '@tanstack/react-query-devtools';
import {BrowserRouter} from 'react-router';
import {injectGlobal} from '@emotion/css';
import {CanvasProvider} from '@workday/canvas-kit-react/common';
import {fonts} from '@workday/canvas-kit-react/fonts';
import {cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

// Canvas tokens are CSS variables; every Canvas Kit component reads them.
import '@workday/canvas-tokens-web/css/base/_variables.css';
import '@workday/canvas-tokens-web/css/brand/_variables.css';
import '@workday/canvas-tokens-web/css/component/_variables.css';
import '@workday/canvas-tokens-web/css/system/_variables.css';
// Sana Canvas theme (the look of Workday's Sana apps). Must come after system so it wins.
// It is switched on by data-theme="sana-canvas" on <html> in index.html.
import '@workday/canvas-tokens-web/css/sana/_variables.css';

import App from './App.tsx';
import {ApiProvider} from './api/ApiProvider.tsx';
import {retryRead} from './api/client';
import {defaultFreshness} from './api/refreshPolicy';
import {SessionProvider} from './auth/session.tsx';

const queryClient = new QueryClient({defaultOptions: {queries: {retry: retryRead, ...defaultFreshness()}}});

// `fonts` is a list of @font-face rules (Sana Sans, IBM Plex Mono), loaded from Workday's CDN.
injectGlobal(...fonts);
injectGlobal({
  'html, body': {
    fontFamily: cssVar(system.fontFamily.default),
    margin: 0,
    minHeight: '100vh',
  },
});

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <CanvasProvider>
      <QueryClientProvider client={queryClient}>
        <SessionProvider>
          <ApiProvider>
            <BrowserRouter>
              <App />
            </BrowserRouter>
          </ApiProvider>
        </SessionProvider>
        {import.meta.env.DEV && <ReactQueryDevtools />}
      </QueryClientProvider>
    </CanvasProvider>
  </StrictMode>,
);
