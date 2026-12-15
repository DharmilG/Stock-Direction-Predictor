/**
 * Internal feature slugs -> plain human English.
 * The UI never renders a raw snake_case feature name.
 */

const LABELS: Record<string, string> = {
  dist_from_52w_high: 'Pullback from 52W high',
  ret_5d_vol_xs_z: '5-day momentum reversal',
  ret_5d_vol: '5-day momentum',
  ret_20d_vol_xs_z: '20-day relative strength',
  ret_20d_vol: '20-day momentum',
  ret_1d_vol: '1-day move',
  deliv_per_z20: 'Delivery volume surge',
  deliv_per: 'Delivery share',
  max_dd_60d: '60-day drawdown rebound',
  amihud_z60: 'Tightening liquidity',
  amihud_20d: 'Trading liquidity',
  ret_60d_vol_xs_z: '60-day relative strength',
  ret_60d_vol_sec_z: '60-day sector-relative strength',
  ret_5d_vol_sec_z: '5-day sector-relative momentum',
  ret_20d_vol_sec_z: '20-day sector-relative strength',
  ret_252_20_vol_xs_z: 'Long-term relative strength',
  ret_252_20_vol: 'Long-term trend',
  dist_from_sma_50: 'Distance from 50-day average',
  sigma_20_sec_z: 'Volatility vs sector peers',
  nifty_ret_60d: 'Market-wide 60-day trend',
  signed_deliv_shock_5d: 'Delivery shock (5D)',
  vol_ratio_20_60: 'Recent volatility pickup',
  sigma_5: '5-day volatility',
  downside_vol_20: 'Downside volatility',
  atr_pct_14: 'Daily trading range',
  overnight_gap_z20: 'Overnight gap pattern',
  sigma_20_xs_z: 'Elevated 20D volatility',
  sigma_20: '20-day volatility',
  sigma_60: '60-day volatility',
  log_turnover_z20: 'Turnover rising vs its own history',
  turnover_z20: 'Turnover rising vs its own history',
  ret_60d_vol: '60-day trend',
  rsi_14: 'RSI momentum',
  macd_hist: 'MACD momentum',
  sma_gap_20: 'Price vs 20-day average',
  dist_from_52w_low: 'Distance off 52W low',
  india_vix_level: 'Market-wide volatility regime',
  ret_252d_20: '252-day trend',
  ret_252d: '252-day trend',
  dist_from_sma_200: 'Distance from 200-day average',
  gap_open_pct: 'Opening gap',
  upper_wick_pct: 'Intraday rejection wick',
  lower_wick_pct: 'Intraday dip buying',
};

const SUFFIXES = ['_xs_z', '_z20', '_z60', '_vol_xs_z', '_vol'];

function humanize(slug: string): string {
  let s = slug;
  for (const suffix of SUFFIXES) {
    if (s.endsWith(suffix)) s = s.slice(0, -suffix.length);
  }
  const words = s.split('_').filter(Boolean);
  const text = words.join(' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function driverLabel(slug: string | null | undefined): string {
  if (!slug) return '—';
  return LABELS[slug] ?? humanize(slug);
}
