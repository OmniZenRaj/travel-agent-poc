// SHORTCUT: dev-only sign-in. It mints a token for a seed worker by running mint_token.py.
// The real fix is OIDC sign-in with Workday as the identity provider, with the service
// verifying Workday's tokens.
import {execFile} from 'node:child_process';
import type {IncomingMessage, ServerResponse} from 'node:http';
import {promisify} from 'node:util';

import type {Plugin} from 'vite';

const run = promisify(execFile);

export type Worker = {worker_id: string; name: string; job_title: string};

const LOOPBACK = new Set(['localhost', '127.0.0.1', '::1', '[::1]']);

/** Why a request must be refused, or null. Pure. `server.host` is '' when unset. */
export function refusal(
  req: {method: string; headers: Record<string, string | undefined>},
  server: {host: string; origin: string},
): string | null {
  if (server.host !== '' && !LOOPBACK.has(server.host)) {
    return 'Dev sign-in is only available when the dev server is bound to loopback.';
  }
  const origin = req.headers['origin'];
  // Browsers send Origin on every POST; only a GET may omit it.
  if (origin === undefined && req.method === 'POST') return 'Origin header required.';
  if (origin !== undefined && origin !== server.origin && origin !== sibling(server.origin)) {
    return 'Origin not allowed.';
  }
  if (req.method === 'POST') {
    const type = (req.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase();
    if (type !== 'application/json') return 'Content-Type must be application/json.';
  }
  return null;
}

/** The same port on the other loopback name (localhost <-> 127.0.0.1). */
function sibling(origin: string): string {
  return origin.includes('//localhost:')
    ? origin.replace('//localhost:', '//127.0.0.1:')
    : origin.replace('//127.0.0.1:', '//localhost:');
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', (chunk: Buffer) => {
      body += chunk;
      if (body.length > 10_000) reject(new Error('body too large'));
    });
    req.on('end', () => resolve(body));
    req.on('error', reject);
  });
}

function send(res: ServerResponse, status: number, body: string, type = 'text/plain') {
  res.statusCode = status;
  res.setHeader('content-type', type);
  res.end(body);
}

function sendJson(res: ServerResponse, status: number, value: unknown) {
  send(res, status, JSON.stringify(value), 'application/json');
}

export function devSignIn(repoRoot: string): Plugin {
  const mint = (...args: string[]) =>
    run('uv', ['run', 'python', 'mint_token.py', ...args], {cwd: repoRoot});

  return {
    name: 'dev-sign-in',
    apply: 'serve',
    async configureServer(server) {
      const workers = (JSON.parse((await mint('--list')).stdout) as Worker[]);

      server.middlewares.use(async (req, res, next) => {
        const path = (req.url ?? '').split('?')[0];
        if (path !== '/dev/workers' && path !== '/dev/token') return next();

        const host = server.config.server.host;
        const port = server.config.server.port ?? 5173;
        const why = refusal(
          {method: req.method ?? '', headers: req.headers as Record<string, string | undefined>},
          {host: typeof host === 'string' ? host : host ? '0.0.0.0' : '', origin: `http://localhost:${port}`},
        );
        if (why) return send(res, 403, why);

        if (path === '/dev/workers' && req.method === 'GET') return sendJson(res, 200, workers);
        if (path === '/dev/token' && req.method === 'POST') {
          let workerId: unknown;
          try {
            workerId = (JSON.parse(await readBody(req)) as {worker_id?: unknown}).worker_id;
          } catch {
            return send(res, 400, 'Body must be JSON: {"worker_id": "..."}.');
          }
          if (typeof workerId !== 'string' || !workers.some((w) => w.worker_id === workerId)) {
            return send(res, 404, 'Unknown worker.');
          }
          try {
            const token = (await mint(workerId)).stdout.trim();
            return sendJson(res, 200, {token});
          } catch (error) {
            // Log mint_token's stderr only: stdout would be a token, and the command line has no secret.
            const stderr = (error as {stderr?: string}).stderr ?? String(error);
            server.config.logger.error(`dev sign-in: mint_token.py failed: ${stderr}`);
            return send(res, 500, 'Could not mint a token; see the dev server console.');
          }
        }
        return send(res, 405, 'Method not allowed.');
      });
    },
  };
}
