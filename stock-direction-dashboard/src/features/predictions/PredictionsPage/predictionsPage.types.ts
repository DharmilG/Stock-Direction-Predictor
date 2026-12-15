export interface PredictionsPageProps {
  onDecisionDate?: (iso: string | null) => void;
  onStatusMeta?: (meta: { vixLabel: string | null; bookVolLabel: string | null }) => void;
}
