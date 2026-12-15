import { useState } from 'react';
import { Button } from '../../../shared/components/Button/Button';
import { Card } from '../../../shared/components/Card/Card';
import type { PredictionGuideProps } from './predictionGuide.types';
import { predictionGuideClasses } from './predictionGuide.styles';

const COLUMNS: Array<{ title: string; body: string }> = [
  {
    title: 'Verdict & Strength',
    body: 'Clean Bullish is the model’s strongest setup. Stretched or Oversold means the timing conflicts with flow — double-check before acting. Strong Avoid is the mirror image on the way down.',
  },
  {
    title: 'Horizon Agreement',
    body: '5D + 20D Up means the fast 5-day call and the 20-day book agree — higher conviction. 5D-only names are short-term bounces: real, but less reliable.',
  },
  {
    title: 'Flow & News Check',
    body: 'Justified means delivery volume confirmed the move. A recent filing with a real catalyst (shown as a colored dot) is worth reading; routine compliance filings are shown as a quiet dash.',
  },
];

export function PredictionGuide({ defaultOpen = false }: PredictionGuideProps) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div>
      <Button
        size="sm"
        variant="quiet"
        aria-expanded={open}
        aria-label="How to read predictions"
        onClick={() => setOpen((v) => !v)}
      >
        ? How to Read Predictions
      </Button>
      {open && (
        <Card eyebrow="Guide" title="How to Read This Page">
          <div className={predictionGuideClasses.grid}>
            {COLUMNS.map((col) => (
              <div key={col.title}>
                <h4 style={{ margin: '0 0 6px', fontSize: 14, fontWeight: 600 }}>{col.title}</h4>
                <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 13 }}>{col.body}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
