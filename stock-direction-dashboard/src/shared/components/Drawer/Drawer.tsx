import { useEffect } from 'react';
import { Button } from '../Button/Button';
import type { DrawerProps } from './drawer.types';
import { drawerClasses } from './drawer.styles';

export function Drawer({ open, title, subtitle, onClose, children }: DrawerProps) {
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <>
      <div className={drawerClasses.overlay} onClick={onClose} aria-hidden="true" />
      <aside
        className={drawerClasses.panel}
        role="dialog"
        aria-modal="true"
        aria-label={title}
      >
        <div className={drawerClasses.header}>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ fontWeight: 600, fontSize: 16 }}>{title}</div>
            {subtitle && <div className="muted" style={{ fontSize: 12 }}>{subtitle}</div>}
          </div>
          <Button
            autoFocus
            variant="quiet"
            size="sm"
            aria-label="Close drawer"
            onClick={onClose}
          >
            ✕
          </Button>
        </div>
        <div className={drawerClasses.body}>{children}</div>
      </aside>
    </>
  );
}
