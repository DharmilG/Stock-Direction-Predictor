/** Human formatting helpers. Raw ISO timestamps never reach the DOM. */

const DASH = '—';

export function formatDate(value: string | null | undefined): string {
  if (!value) return DASH;
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return DASH;
  return d.toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    timeZone: 'UTC',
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
