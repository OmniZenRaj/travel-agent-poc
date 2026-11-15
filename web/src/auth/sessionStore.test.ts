import {describe, expect, it} from 'vitest';

import {clearSession, readEndedReason, readSession, writeSession} from './sessionStore.ts';

function memoryStorage(): Storage {
  const m = new Map<string, string>();
  return {
    get length() {
      return m.size;
    },
    clear: () => m.clear(),
    getItem: (k) => m.get(k) ?? null,
    key: (i) => [...m.keys()][i] ?? null,
    removeItem: (k) => void m.delete(k),
    setItem: (k, v) => void m.set(k, v),
  };
}

const throwing: Storage = new Proxy({} as Storage, {
  get: () => () => {
    throw new Error('storage blocked');
  },
});

const session = {token: 't', workerId: 'W-1001'};

describe('sessionStore', () => {
  it('reads back what was written', () => {
    const s = memoryStorage();
    writeSession(s, session);
    expect(readSession(s)).toEqual(session);
  });

  it('reads null when nothing is stored or there is no storage', () => {
    expect(readSession(memoryStorage())).toBeNull();
    expect(readSession(null)).toBeNull();
  });

  it('clear with expired leaves the reason and no session', () => {
    const s = memoryStorage();
    writeSession(s, session);
    clearSession(s, 'expired');
    expect(readSession(s)).toBeNull();
    expect(readEndedReason(s)).toBe('expired');
  });

  it('a plain clear leaves no reason; a new session clears an old reason', () => {
    const s = memoryStorage();
    clearSession(s, 'expired');
    writeSession(s, session);
    expect(readEndedReason(s)).toBeNull();
    clearSession(s);
    expect(readEndedReason(s)).toBeNull();
  });

  it('tolerates a storage that throws', () => {
    expect(readSession(throwing)).toBeNull();
    expect(readEndedReason(throwing)).toBeNull();
    expect(() => writeSession(throwing, session)).not.toThrow();
    expect(() => clearSession(throwing, 'expired')).not.toThrow();
  });

  it('reads a malformed stored value as no session', () => {
    const s = memoryStorage();
    s.setItem('travel.session', '{not json');
    expect(readSession(s)).toBeNull();
    s.setItem('travel.session', JSON.stringify({token: 1}));
    expect(readSession(s)).toBeNull();
  });
});
