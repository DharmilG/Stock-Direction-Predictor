import { useRef, type KeyboardEvent } from 'react';
import type { TabsProps } from './tabs.types';
import { tabsClasses } from './tabs.styles';

export function Tabs<T extends string>({
  options,
  value,
  onChange,
  ariaLabel = 'Tabs',
}: TabsProps<T>) {
  const refs = useRef<Array<HTMLButtonElement | null>>([]);

  const onKeyDown = (index: number) => (e: KeyboardEvent) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const dir = e.key === 'ArrowRight' ? 1 : -1;
    const next = (index + dir + options.length) % options.length;
    const opt = options[next];
    if (!opt) return;
    onChange(opt.value);
    refs.current[next]?.focus();
  };

  return (
    <div className={tabsClasses.root} role="tablist" aria-label={ariaLabel}>
      {options.map((opt, i) => (
        <button
          key={opt.value}
          ref={(el) => {
            refs.current[i] = el;
          }}
          type="button"
          role="tab"
          aria-selected={opt.value === value}
          className={tabsClasses.button}
          onClick={() => onChange(opt.value)}
          onKeyDown={onKeyDown(i)}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}
