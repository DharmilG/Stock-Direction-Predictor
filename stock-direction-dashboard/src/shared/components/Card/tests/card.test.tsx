import { render, screen } from '@testing-library/react';
import { Card } from '../Card';

describe('Card', () => {
  it('renders title, eyebrow and children', () => {
    render(
      <Card title="Top Likely to Rise" eyebrow="Next 5 Sessions">
        <p>body</p>
      </Card>,
    );
    expect(screen.getByText('Top Likely to Rise')).toBeInTheDocument();
    expect(screen.getByText('body')).toBeInTheDocument();
  });

  it('flush mode skips the padded body wrapper', () => {
    render(
      <Card flush>
        <p>raw</p>
      </Card>,
    );
    expect(screen.getByText('raw').parentElement).not.toHaveClass('card-body');
  });
});
