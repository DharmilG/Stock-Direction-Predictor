import { describe, expect, it } from 'vitest';
import { formatDate, parseSessionDate } from './format';

describe('formatDate (M8.1 UTC day-shift regression)', () => {
  it('renders date-only strings on the stated day, whatever the timezone', () => {
    expect(formatDate('2026-12-14')).toBe('Dec 14, 2026');
    expect(formatDate('2026-12-07')).toBe('Dec 7, 2026');
    expect(formatDate('2026-12-04')).toBe('Dec 4, 2026');
    expect(formatDate('2027-01-04')).toBe('Jan 4, 2027');
  });

  it('parses date-only components without UTC-midnight shifting', () => {
    const d = parseSessionDate('2026-12-14');
    expect(d?.getFullYear()).toBe(2026);
    expect(d?.getMonth()).toBe(11);
    expect(d?.getDate()).toBe(14);
  });

  it('still formats full timestamps in UTC', () => {
    expect(formatDate('2026-12-14T17:48:58.222716+00:00')).toBe('Dec 14, 2026');
  });

  it('returns the dash for missing or invalid values', () => {
    expect(formatDate(null)).toBe('—');
    expect(formatDate(undefined)).toBe('—');
    expect(formatDate('not-a-date')).toBe('—');
  });
});
