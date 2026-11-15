import type {MonetaryAmount} from './api/types';

// The amount is a decimal string and goes to Intl as a string: Number() would round it as a float.
export function formatMoney(m: MonetaryAmount, locale?: string): string {
  return new Intl.NumberFormat(locale, {style: 'currency', currency: m.currency}).format(
    m.amount as unknown as number, // SHORTCUT: lib typings accept only number; engines accept a numeric string (Intl.NumberFormat v3). Real fix: TS lib update.
  );
}

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

// A zone-less wall-clock string such as 2026-11-17T12:23:00. Read as parts; no Date zone shift.
export function formatLocalTime(wallClock: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})/.exec(wallClock);
  if (!m) return wallClock;
  const [, y, mo, d, hh, mm] = m;
  const weekday = WEEKDAYS[new Date(Date.UTC(Number(y), Number(mo) - 1, Number(d))).getUTCDay()];
  return `${weekday} ${hh}:${mm}`;
}

// ISO 8601 duration such as PT5H2M or P1DT2H -> "5h 2m" / "1d 2h".
export function formatDuration(iso: string): string {
  const m = /^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$/.exec(iso);
  if (!m) return iso;
  const parts = [
    m[1] ? `${Number(m[1])}d` : '',
    m[2] ? `${Number(m[2])}h` : '',
    m[3] ? `${Number(m[3])}m` : '',
  ].filter(Boolean);
  return parts.length ? parts.join(' ') : '0m';
}

export function formatFee(m: MonetaryAmount | null | undefined, locale?: string): string {
  if (m == null) return 'Fee not stated';
  // The amount is a decimal string; zero is the only value tested, and only by its digits.
  if (/^0*(\.0*)?$/.test(m.amount)) return 'Free';
  return formatMoney(m, locale);
}

export interface InstantOptions {
  now?: Date;
  locale?: string;
  timeZone?: string;
}

// A real instant, shown in the viewer's locale and zone: "4:00 PM" today, else "Nov 17, 4:00 PM".
export function formatInstant(iso: string, {now = new Date(), locale, timeZone}: InstantOptions = {}): string {
  const at = new Date(iso);
  const day = (d: Date) => new Intl.DateTimeFormat(locale, {timeZone, dateStyle: 'short'}).format(d);
  const time: Intl.DateTimeFormatOptions = {hour: 'numeric', minute: '2-digit', timeZone};
  if (day(at) === day(now)) return new Intl.DateTimeFormat(locale, time).format(at);
  return new Intl.DateTimeFormat(locale, {...time, month: 'short', day: 'numeric'}).format(at);
}

export function formatDay(iso: string, {locale, timeZone}: InstantOptions = {}): string {
  return new Intl.DateTimeFormat(locale, {month: 'short', day: 'numeric', timeZone}).format(new Date(iso));
}

// "A" / "A and B" / "A, B and C"
export function joinNames(names: string[]): string {
  if (names.length <= 1) return names.join('');
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}
