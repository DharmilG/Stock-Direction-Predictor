import type { CatalystContext } from '../../../shared/types/domain';

export interface FlowTagPillProps {
  tag: string | null | undefined;
}

export interface CatalystPillProps {
  ctx: CatalystContext | null | undefined;
}
