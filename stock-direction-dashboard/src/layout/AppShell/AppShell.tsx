import { NAV_ITEMS } from '../../shared/constants/copy';
import { Button } from '../../shared/components/Button/Button';
import { StatusPill } from '../../shared/components/StatusPill/StatusPill';
import { formatDate } from '../../shared/utils/format';
import type { AppShellProps } from './appShell.types';
import { appShellClasses, navLinkClassName } from './appShell.styles';

export function AppShell({
  route,
  onNavigate,
  decisionDate,
  vixLabel,
  onRefresh,
  refreshing = false,
  children,
}: AppShellProps) {
  return (
    <div className={appShellClasses.root}>
      <header className={appShellClasses.topbar}>
        <div className={appShellClasses.brand}>
          Alpha Engine
          <span className={appShellClasses.brandSub}>Live Shadow · Variant B Champion</span>
        </div>
        <nav className={appShellClasses.nav} aria-label="Primary">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.path}
              type="button"
              className={navLinkClassName(route === item.path)}
              aria-current={route === item.path ? 'page' : undefined}
              onClick={() => onNavigate(item.path)}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <div className={appShellClasses.status}>
          <span className="muted" style={{ fontSize: 12 }}>
            Decision{' '}
            <span className="num" style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
              {formatDate(decisionDate)}
            </span>
          </span>
          {vixLabel && <span className="muted" style={{ fontSize: 12 }}>{vixLabel}</span>}
          <StatusPill label="Paper" tone="ok" title="Paper / shadow research mode. No orders are sent." />
          <Button size="sm" onClick={onRefresh} disabled={refreshing} aria-label="Refresh live data">
            {refreshing ? 'Refreshing…' : 'Refresh'}
          </Button>
        </div>
      </header>
      <main className={appShellClasses.main}>{children}</main>
    </div>
  );
}
