import { cn } from '../../utils/cn';
import type { ButtonSize, ButtonVariant } from './button.types';

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary: 'btn-primary',
  quiet: 'btn-quiet',
  danger: 'btn-danger',
  default: '',
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: 'btn-sm',
  md: '',
};

export function buttonClassName(
  variant: ButtonVariant = 'default',
  size: ButtonSize = 'md',
  extra?: string,
): string {
  return cn('btn', VARIANT_CLASSES[variant], SIZE_CLASSES[size], extra);
}
