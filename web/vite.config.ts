import path from 'node:path';

import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

import {devSignIn} from './dev/signIn.ts';

const repoRoot = path.resolve(import.meta.dirname, '..');

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), devSignIn(repoRoot)],
  // canvas-kit's use-resize-observer nests its own react-dom 18; dedupe keeps one React in dev.
  resolve: {dedupe: ['react', 'react-dom']},
  server: {port: 5173, strictPort: true},
});
