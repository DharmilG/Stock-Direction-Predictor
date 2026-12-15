import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { PredictionGuide } from '../PredictionGuide';

describe('PredictionGuide', () => {
  it('is collapsed by default and expands on toggle', async () => {
    render(<PredictionGuide />);
    expect(screen.queryByText('Verdict & Strength')).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /How to read predictions/i }));
    expect(screen.getByText('Verdict & Strength')).toBeInTheDocument();
    expect(screen.getByText('Horizon Agreement')).toBeInTheDocument();
    expect(screen.getByText('Flow & News Check')).toBeInTheDocument();
  });
});
