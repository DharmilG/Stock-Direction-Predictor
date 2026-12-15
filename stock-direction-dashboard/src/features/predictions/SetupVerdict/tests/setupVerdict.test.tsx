import { render, screen } from '@testing-library/react';
import { computeVerdict } from '../verdict';
import { SetupVerdict } from '../SetupVerdict';

describe('computeVerdict', () => {
  it('risers: aligned + justified/neutral + no negative Kev is Clean Bullish', () => {
    expect(
      computeVerdict({ alignment: 'ALIGNED_UP', flowTag: 'JUSTIFIED_UP', catalystDirection: 'neutral', side: 'rise' }),
    ).toEqual({ label: 'Clean Bullish', tone: 'green' });
    expect(
      computeVerdict({ alignment: 'ALIGNED_UP', flowTag: 'NEUTRAL', catalystDirection: null, side: 'rise' }).label,
    ).toBe('Clean Bullish');
  });

  it('risers: justified down or negative Kev is Oversold · Check Risk', () => {
    expect(
      computeVerdict({ alignment: 'ALIGNED_UP', flowTag: 'JUSTIFIED_DOWN', catalystDirection: null, side: 'rise' }).label,
    ).toBe('Oversold · Check Risk');
    expect(
      computeVerdict({ alignment: 'ALIGNED_UP', flowTag: 'NEUTRAL', catalystDirection: 'mildly_negative', side: 'rise' }).tone,
    ).toBe('amber');
  });

  it('risers: unjustified spike is Stretched · Watch; 5d-only is Short-Term Bounce', () => {
    expect(
      computeVerdict({ alignment: 'ALIGNED_UP', flowTag: 'UNJUSTIFIED_SPIKE', catalystDirection: null, side: 'rise' }).label,
    ).toBe('Stretched · Watch');
    expect(
      computeVerdict({ alignment: '5D_ONLY_UP', flowTag: 'NEUTRAL', catalystDirection: null, side: 'rise' }),
    ).toEqual({ label: 'Short-Term Bounce', tone: 'muted' });
  });

  it('fallers: justified down is Strong Avoid; other aligned is Bearish Aligned; 5d-only is Short-Term Pullback', () => {
    expect(
      computeVerdict({ alignment: 'ALIGNED_DOWN', flowTag: 'JUSTIFIED_DOWN', catalystDirection: null, side: 'fall' }),
    ).toEqual({ label: 'Strong Avoid', tone: 'red' });
    expect(
      computeVerdict({ alignment: 'ALIGNED_DOWN', flowTag: 'UNJUSTIFIED_DIP', catalystDirection: null, side: 'fall' }).label,
    ).toBe('Bearish Aligned');
    expect(
      computeVerdict({ alignment: '5D_ONLY_DOWN', flowTag: 'NEUTRAL', catalystDirection: null, side: 'fall' }).label,
    ).toBe('Short-Term Pullback');
  });

  it('component renders dot + label', () => {
    render(
      <SetupVerdict alignment="ALIGNED_UP" flowTag="JUSTIFIED_UP" catalystDirection="neutral" side="rise" />,
    );
    expect(screen.getByText('Clean Bullish')).toBeInTheDocument();
  });
});
