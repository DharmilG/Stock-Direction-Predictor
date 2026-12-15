export type StatusTone = 'ok' | 'warn' | 'bad' | 'muted';

export interface StatusPillProps {
  label: string;
  tone?: StatusTone;
  title?: string;
}
