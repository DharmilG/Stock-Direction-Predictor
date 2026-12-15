import { render, screen } from '@testing-library/react';
import { CatalystPill, FlowTagPill } from '../ContextPills';

describe('ContextPills', () => {
  it('renders flow tag labels as dot + text', () => {
    render(<FlowTagPill tag="UNJUSTIFIED_SPIKE" />);
    expect(screen.getByText('Unjustified Spike')).toBeInTheDocument();
  });

  it('renders scored catalyst with direction and short type', () => {
    render(
      <CatalystPill
        ctx={{
          status: 'SCORED',
          direction: 'mildly_positive',
          materiality: 0.42,
          catalyst_type: 'order_or_contract_win',
          headline: 'Press Release',
        }}
      />,
    );
    expect(screen.getByText('Mildly Positive · Order Win')).toBeInTheDocument();
  });

  it('renders muted dash for missing, no-filing and routine-neutral catalysts', () => {
    const { rerender } = render(<CatalystPill ctx={null} />);
    expect(screen.getByText('—')).toBeInTheDocument();
    rerender(
      <CatalystPill
        ctx={{ status: 'NO_RECENT_FILING', direction: null, materiality: null, catalyst_type: null, headline: null }}
      />,
    );
    expect(screen.getByText('—')).toBeInTheDocument();
    rerender(
      <CatalystPill
        ctx={{ status: 'SCORED', direction: 'neutral', materiality: 0.1, catalyst_type: 'routine_compliance', headline: 'General Updates' }}
      />,
    );
    expect(screen.getByText('—')).toBeInTheDocument();
  });

  it('renders explicit offline fallback', () => {
    render(
      <CatalystPill
        ctx={{ status: 'KEV_OFFLINE', direction: null, materiality: null, catalyst_type: null, headline: null }}
      />,
    );
    expect(screen.getByText('Kev Offline')).toBeInTheDocument();
  });
});
