import path from 'node:path';

import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

import {devSignIn} from './dev/signIn.ts';

const repoRoot = path.resolve(import.meta.dirname, '..');

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), devSignIn(repoRoot)],
  server: {port: 5173, strictPort: true},
});
