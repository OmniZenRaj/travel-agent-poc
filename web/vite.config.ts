import path from 'node:path';

import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

import {devSignIn} from './dev/signIn.ts';

const repoRoot = path.resolve(import.meta.dirname, '..');

// The tests check times as the seed travelers see them (Vancouver). Pin the zone for test runs so
// they pass on any machine, CI's UTC runners included; the test workers inherit it.
if (process.env.VITEST) process.env.TZ = 'America/Vancouver';

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), devSignIn(repoRoot)],
  // canvas-kit's use-resize-observer nests its own react-dom 18; dedupe keeps one React in dev.
  resolve: {dedupe: ['react', 'react-dom']},
  server: {port: 5173, strictPort: true},
});
