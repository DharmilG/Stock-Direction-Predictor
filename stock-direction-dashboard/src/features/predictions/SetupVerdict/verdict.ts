import type { SetupVerdictInput, SetupVerdictResult } from './setupVerdict.types';

/**
 * Deterministic UI-only verdict. Read-only display logic: it reads the
 * model's alignment/flow/catalyst context and never feeds back into scores.
 */
export function computeVerdict(input: SetupVerdictInput): SetupVerdictResult {
  const { alignment, flowTag, catalystDirection, side } = input;
  const kevNegative =
    catalystDirection === 'mildly_negative' ||
    catalystDirection === 'strongly_negative';

  if (side === 'rise') {
    if (alignment === 'ALIGNED_UP') {
      if (flowTag === 'UNJUSTIFIED_SPIKE') {
        return { label: 'Stretched · Watch', tone: 'amber' };
      }
      if (flowTag === 'JUSTIFIED_DOWN' || kevNegative) {
        return { label: 'Oversold · Check Risk', tone: 'amber' };
      }
      return { label: 'Clean Bullish', tone: 'green' };
    }
    return { label: 'Short-Term Bounce', tone: 'muted' };
  }

  if (alignment === 'ALIGNED_DOWN') {
    if (flowTag === 'JUSTIFIED_DOWN') {
      return { label: 'Strong Avoid', tone: 'red' };
    }
    return { label: 'Bearish Aligned', tone: 'red' };
  }
  return { label: 'Short-Term Pullback', tone: 'muted' };
}
