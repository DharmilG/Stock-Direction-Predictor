import { useCallback, useEffect, useState } from 'react';
import { AppShell } from './layout/AppShell/AppShell';
import { PredictionsPage } from './features/predictions/PredictionsPage/PredictionsPage';
import { PortfolioPage } from './features/portfolio/PortfolioPage/PortfolioPage';
import { TrackerPage } from './features/tracker/TrackerPage/TrackerPage';
import { NAV_ITEMS, type RoutePath } from './shared/constants/copy';
import { useLivePredictions } from './shared/hooks/useLivePredictions';

function readRoute(): RoutePath {
  const raw = window.location.hash.replace(/^#/, '').trim();
  const match = NAV_ITEMS.find((item) => item.path === raw);
  if (match) return match.path;
  const fromPath = NAV_ITEMS.find((item) => item.path === window.location.pathname);
  return fromPath?.path ?? '/';
}

export default function App() {
  const [route, setRoute] = useState<RoutePath>(readRoute);
  const [decisionDate, setDecisionDate] = useState<string | null>(null);
  const [statusMeta, setStatusMeta] = useState<{
    vixLabel: string | null;
    bookVolLabel: string | null;
  }>({ vixLabel: null, bookVolLabel: null });
  const { refresh } = useLivePredictions('b');

  useEffect(() => {
    const onChange = () => setRoute(readRoute());
    window.addEventListener('hashchange', onChange);
    window.addEventListener('popstate', onChange);
    return () => {
      window.removeEventListener('hashchange', onChange);
      window.removeEventListener('popstate', onChange);
    };
  }, []);

  useEffect(() => {
    const item = NAV_ITEMS.find((i) => i.path === route);
    document.title = `${item?.label ?? 'Predictions'} · Alpha Engine Live`;
  }, [route]);

  const navigate = useCallback((path: RoutePath) => {
    window.history.pushState(null, '', path);
    window.location.hash = path;
    setRoute(path);
    window.scrollTo({ top: 0 });
  }, []);

  const [refreshKey, setRefreshKey] = useState(0);
  const handleRefresh = useCallback(() => {
    refresh();
    // Pages own their resources; remounting the active page re-reads it.
    setRefreshKey((k) => k + 1);
  }, [refresh]);

  return (
    <AppShell
      route={route}
      onNavigate={navigate}
      decisionDate={decisionDate}
      vixLabel={statusMeta.vixLabel}
      onRefresh={handleRefresh}
    >
      {route === '/' && (
        <PredictionsPage
          key={`pred-${refreshKey}`}
          onDecisionDate={setDecisionDate}
          onStatusMeta={setStatusMeta}
        />
      )}
      {route === '/portfolio' && (
        <PortfolioPage key={`port-${refreshKey}`} onDecisionDate={setDecisionDate} />
      )}
      {route === '/tracker' && <TrackerPage key={`track-${refreshKey}`} />}
    </AppShell>
  );
}
