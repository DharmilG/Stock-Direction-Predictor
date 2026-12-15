import { computeVerdict } from './verdict';
import type { SetupVerdictProps } from './setupVerdict.types';
import { verdictDotClass } from './setupVerdict.styles';
import { cn } from '../../../shared/utils/cn';

export function SetupVerdict(props: SetupVerdictProps) {
  const verdict = computeVerdict(props);
  return (
    <span className="dot-label">
      <span className={cn('dot', verdictDotClass(verdict.tone))} aria-hidden="true" />
      {verdict.label}
    </span>
  );
}
