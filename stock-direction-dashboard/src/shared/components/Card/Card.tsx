import type { CardProps } from './card.types';
import { cardClasses } from './card.styles';

export function Card({ title, eyebrow, actions, flush = false, children }: CardProps) {
  return (
    <section className={cardClasses.root}>
      {(title || actions) && (
        <header className={cardClasses.header}>
          <div>
            {eyebrow && <div className={cardClasses.eyebrow}>{eyebrow}</div>}
            {title && <h3 className={cardClasses.title}>{title}</h3>}
          </div>
          {actions && <div className={cardClasses.actions}>{actions}</div>}
        </header>
      )}
      {flush ? children : <div className={cardClasses.body}>{children}</div>}
    </section>
  );
}
