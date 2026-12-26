/** Human formatting helpers. Raw ISO timestamps never reach the DOM. */

const DASH = '—';

const DATE_ONLY = /^(\d{4})-(\d{2})-(\d{2})$/;

/**
 * Parse a session date without timezone day-shift. Date-only strings
 * (`YYYY-MM-DD`) are constructed in LOCAL time from their components —
 * `new Date('2026-12-14')` is UTC midnight and renders as Dec 13 in
 * UTC-negative timezones (the M8.1 display bug). Full timestamps fall back
 * to the standard parser rendered in UTC.
 */
export function parseSessionDate(value: string): Date | null {
  const m = DATE_ONLY.exec(value.trim());
  if (m) {
    return new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  }
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return DASH;
  const d = parseSessionDate(value);
  if (!d) return DASH;
  const isDateOnly = DATE_ONLY.test(value.trim());
  return d.toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    ...(isDateOnly ? {} : { timeZone: 'UTC' }),
  });
}

export function formatScore(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return DASH;
  const sign = value > 0 ? '+' : value < 0 ? '−' : '';
  return `${sign}${Math.abs(value).toFixed(2)}`;
}

export function formatPct(fraction: number | null | undefined, digits = 1): string {
  if (fraction == null || !Number.isFinite(fraction)) return DASH;
  return `${(fraction * 100).toFixed(digits)}%`;
}

export function formatPctValue(pctPoints: number | null | undefined, digits = 1): string {
  if (pctPoints == null || !Number.isFinite(pctPoints)) return DASH;
  const sign = pctPoints > 0 ? '+' : pctPoints < 0 ? '−' : '';
  return `${sign}${Math.abs(pctPoints).toFixed(digits)}%`;
}

export function formatInr(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return DASH;
  return `₹${value.toLocaleString('en-IN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function formatInt(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return DASH;
  return `${Math.round(value).toLocaleString('en-IN')}`;
}

export function formatBps(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return DASH;
  const sign = value > 0 ? '+' : value < 0 ? '−' : '';
  return `${sign}${Math.abs(value).toFixed(1)} bps`;
}

export function scoreClass(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value === 0) return '';
  return value > 0 ? 'pos' : 'neg';
}
