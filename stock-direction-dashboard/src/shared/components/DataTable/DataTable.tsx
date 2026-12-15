import { useState } from 'react';
import { EmptyState } from '../EmptyState/EmptyState';
import type { DataTableProps } from './dataTable.types';
import { dataTableClasses, thClassName } from './dataTable.styles';

export function DataTable<T>({
  columns,
  rows,
  rowKey,
  emptyTitle = 'No rows',
  emptyDetail,
  onRowClick,
  ariaLabel,
}: DataTableProps<T>) {
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 } | null>(null);

  const sorted = [...rows];
  if (sort) {
    const col = columns.find((c) => c.key === sort.key);
    if (col?.sortValue) {
      sorted.sort((a, b) => {
        const va = col.sortValue?.(a);
        const vb = col.sortValue?.(b);
        if (va == null && vb == null) return 0;
        if (va == null) return 1;
        if (vb == null) return -1;
        return (va < vb ? -1 : va > vb ? 1 : 0) * sort.dir;
      });
    }
  }

  if (!rows.length) {
    return <EmptyState title={emptyTitle} detail={emptyDetail} />;
  }

  return (
    <div className={dataTableClasses.wrap}>
      <table className={dataTableClasses.table} aria-label={ariaLabel}>
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col.key} className={thClassName(col.align)}>
                {col.sortable && col.sortValue ? (
                  <button
                    type="button"
                    className="sort-btn"
                    aria-label={`Sort by ${col.label}`}
                    onClick={() => {
                      setSort((prev) =>
                        prev?.key === col.key
                          ? { key: col.key, dir: prev.dir === 1 ? -1 : 1 }
                          : { key: col.key, dir: 1 },
                      );
                    }}
                  >
                    {col.label}
                    {sort?.key === col.key ? (sort.dir === 1 ? ' ↑' : ' ↓') : ''}
                  </button>
                ) : (
                  col.label
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => {
            const key = rowKey(row);
            return (
              <tr
                key={key}
                className={onRowClick ? dataTableClasses.clickableRow : undefined}
                tabIndex={onRowClick ? 0 : undefined}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                onKeyDown={
                  onRowClick
                    ? (e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onRowClick(row);
                        }
                      }
                    : undefined
                }
              >
                {columns.map((col) => (
                  <td key={col.key} className={thClassName(col.align)}>
                    {col.render ? col.render(row) : String((row as Record<string, unknown>)[col.key] ?? '—')}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
