import { cn } from '../../shared/utils/cn';

export const appShellClasses = {
  root: 'app-shell',
  topbar: 'topbar',
  brand: 'topbar-brand',
  brandSub: 'brand-sub',
  nav: 'topnav',
  status: 'topbar-status',
  main: 'page',
} as const;

export function navLinkClassName(active: boolean): string {
  return cn('topnav-link', active && 'active');
}
