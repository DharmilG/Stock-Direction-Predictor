export type VerdictTone = 'green' | 'red' | 'amber' | 'muted';

export interface SetupVerdictInput {
  alignment: string | null | undefined;
  flowTag: string | null | undefined;
  catalystDirection: string | null | undefined;
  side: 'rise' | 'fall';
}

export interface SetupVerdictResult {
  label: string;
  tone: VerdictTone;
}

export type SetupVerdictProps = SetupVerdictInput;
