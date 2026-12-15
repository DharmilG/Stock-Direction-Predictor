import { render, screen } from '@testing-library/react';
import { TrackerKpiRow } from '../TrackerKpiRow';

describe('TrackerKpiRow', () => {
  it('shows Pending before any cohort grades', () => {
    render(
      <TrackerKpiRow cum5dIc={null} hitRate={null} paperCagr={null} benchCagr={null} resolvedCount={197} pendingCount={197} />,
    );
    expect(screen.getAllByText('Pending').length).toBeGreaterThanOrEqual(3);
    expect(screen.getByText('197 / 197')).toBeInTheDocument();
  });

  it('formats measured values', () => {
    render(
      <TrackerKpiRow cum5dIc={0.094} hitRate={0.5} paperCagr={0.058} benchCagr={0.01} resolvedCount={197} pendingCount={394} />,
    );
    expect(screen.getByText('+0.09')).toBeInTheDocument();
    expect(screen.getByText('50.0%')).toBeInTheDocument();
  });
});
