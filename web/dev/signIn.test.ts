import {describe, expect, it} from 'vitest';

import {refusal} from './signIn.ts';

const server = {host: 'localhost', origin: 'http://localhost:5173'};
const post = {
  method: 'POST',
  headers: {origin: 'http://localhost:5173', 'content-type': 'application/json'},
};

describe('refusal', () => {
  it('allows loopback, own origin, JSON', () => {
    expect(refusal(post, server)).toBeNull();
  });

  it('allows a GET with no Origin header (same-origin fetch)', () => {
    expect(refusal({method: 'GET', headers: {}}, server)).toBeNull();
  });

  it('refuses the 127.0.0.1 origin (the API allows only http://localhost:5173)', () => {
    const req = {...post, headers: {...post.headers, origin: 'http://127.0.0.1:5173'}};
    expect(refusal(req, {...server, host: '127.0.0.1'})).not.toBeNull();
  });

  it.each(['0.0.0.0', '192.168.1.5', 'true'])('refuses a non-loopback bind %s', (host) => {
    expect(refusal(post, {...server, host})).not.toBeNull();
  });

  it('refuses a foreign Origin', () => {
    const req = {...post, headers: {...post.headers, origin: 'https://evil.example'}};
    expect(refusal(req, server)).not.toBeNull();
  });

  it('refuses a POST with no Origin', () => {
    expect(
      refusal({method: 'POST', headers: {'content-type': 'application/json'}}, server),
    ).not.toBeNull();
  });

  it('refuses a POST that is not application/json', () => {
    const req = {...post, headers: {...post.headers, 'content-type': 'text/plain'}};
    expect(refusal(req, server)).not.toBeNull();
  });

  it('refuses a POST with no content type', () => {
    expect(refusal({method: 'POST', headers: {origin: server.origin}}, server)).not.toBeNull();
  });
});
