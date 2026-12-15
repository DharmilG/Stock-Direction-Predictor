const FLOW_DOTS: Record<string, string> = {
  JUSTIFIED_UP: 'dot-green',
  JUSTIFIED_DOWN: 'dot-red',
  UNJUSTIFIED_SPIKE: 'dot-amber',
  UNJUSTIFIED_DIP: 'dot-amber',
  NEUTRAL: '',
};

export function flowDotClass(tag: string | null | undefined): string {
  return FLOW_DOTS[tag ?? ''] ?? '';
}
