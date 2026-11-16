import {describe, expect, it} from 'vitest';
import {formatDay, formatDuration, formatFee, formatInstant, formatLocalTime, formatMoney, joinNames} from './format';

describe('formatMoney', () => {
  it('passes the decimal string to Intl and rounds only to the currency places', () => {
    expect(formatMoney({amount: '1234567.891', currency: 'USD'}, 'en-US')).toBe('$1,234,567.89');
  });
  it('keeps digits a float cannot hold', () => {
    expect(formatMoney({amount: '12345678901234567.89', currency: 'USD'}, 'en-US')).toBe('$12,345,678,901,234,567.89');
  });
  it('carries the currency', () => {
    expect(formatMoney({amount: '253.99', currency: 'CAD'}, 'en-US')).toBe('CA$253.99');
  });
});

describe('formatLocalTime', () => {
  it('shows weekday and wall-clock time', () => {
    expect(formatLocalTime('2026-11-17T12:23:00')).toBe('Tue 12:23');
  });
  it('does not depend on the machine zone', () => {
    // The test runner is Node; the app's tsconfig has no Node types, so reach process by name.
    const env = (globalThis as unknown as {process: {env: Record<string, string | undefined>}}).process.env;
    const before = env.TZ;
    try {
      const out = ['Asia/Tokyo', 'America/Vancouver', 'Pacific/Kiritimati'].map((tz) => {
        env.TZ = tz;
        return formatLocalTime('2026-11-17T00:05:00');
      });
      expect(out).toEqual(['Tue 00:05', 'Tue 00:05', 'Tue 00:05']);
    } finally {
      if (before === undefined) delete env.TZ;
      else env.TZ = before;
    }
  });
});

describe('formatDuration', () => {
  it('formats hours and minutes', () => {
    expect(formatDuration('PT5H2M')).toBe('5h 2m');
    expect(formatDuration('PT45M')).toBe('45m');
    expect(formatDuration('PT3H')).toBe('3h');
    expect(formatDuration('P1DT2H')).toBe('1d 2h');
  });
  it('returns an unreadable value as given', () => {
    expect(formatDuration('soon')).toBe('soon');
  });
});

describe('formatFee', () => {
  it('says when the fee is not stated', () => {
    expect(formatFee(null)).toBe('Fee not stated');
  });
  it('says Free for zero', () => {
    expect(formatFee({amount: '0', currency: 'USD'})).toBe('Free');
    expect(formatFee({amount: '0.00', currency: 'USD'})).toBe('Free');
  });
  it('formats a fee', () => {
    expect(formatFee({amount: '40', currency: 'USD'}, 'en-US')).toBe('$40.00');
  });
});

describe('formatInstant', () => {
  // A fixed UTC-8 zone, so the expected times do not depend on the machine's time zone data:
  // America/Vancouver went to permanent UTC-7 on 2026-11-01 (tz 2026b), and older data disagrees.
  const opts = {locale: 'en-US', timeZone: 'Etc/GMT+8'};
  const now = new Date('2026-11-16T20:00:00Z'); // 12:00 Nov 16 at UTC-8
  it('shows only the time for today', () => {
    expect(formatInstant('2026-11-17T00:00:00Z', {...opts, now})).toBe('4:00 PM');
  });
  it('adds the date for another day', () => {
    expect(formatInstant('2026-11-18T00:00:00Z', {...opts, now})).toBe('Nov 17, 4:00 PM');
  });
  it('formats a day', () => {
    expect(formatDay('2026-11-18T00:00:00Z', opts)).toBe('Nov 17');
  });
});

describe('joinNames', () => {
  it('joins in plain English', () => {
    expect(joinNames(['A'])).toBe('A');
    expect(joinNames(['A', 'B'])).toBe('A and B');
    expect(joinNames(['A', 'B', 'C'])).toBe('A, B and C');
  });
});
