import { describe, expect, it } from 'vitest';
import { driverLabel } from './driverLabels';

describe('driverLabel', () => {
  it('translates known slugs to plain English', () => {
    expect(driverLabel('dist_from_52w_high')).toBe('Pullback from 52W high');
    expect(driverLabel('ret_5d_vol_xs_z')).toBe('5-day momentum reversal');
    expect(driverLabel('deliv_per_z20')).toBe('Delivery volume surge');
    expect(driverLabel('max_dd_60d')).toBe('60-day drawdown rebound');
    expect(driverLabel('amihud_z60')).toBe('Tightening liquidity');
    expect(driverLabel('sigma_20_xs_z')).toBe('Elevated 20D volatility');
    expect(driverLabel('ret_20d_vol_xs_z')).toBe('20-day relative strength');
  });

  it('never returns raw snake_case for unknown slugs', () => {
    const label = driverLabel('some_new_feature_z20');
    expect(label).not.toContain('_');
    expect(label.length).toBeGreaterThan(0);
  });

  it('handles missing slugs', () => {
    expect(driverLabel(null)).toBe('—');
    expect(driverLabel(undefined)).toBe('—');
  });
});
