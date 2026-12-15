# Design System — Alpha Engine Live Workstation

Codification of Vercel's Geist Design System and Web Interface Guidelines
(vercel.com/design/guidelines) as the strict contract for this app. Every
component in `src/` must follow these tokens and rules; deviations require
updating this file first.

## Palette (exact Vercel Geist tokens)

| Token | Value | Use |
|---|---|---|
| `--canvas` (`--ds-background-200`) | `#fafafa` | Page canvas |
| `--surface` (`--ds-background-100`) | `#ffffff` | Cards, tables, inputs, buttons |
| `--border` (`--ds-gray-alpha-200`) | `#ebebeb` | 1px hairline borders everywhere |
| `--text-primary` (`--ds-gray-1000`) | `#171717` | Ink, headings, primary button fill |
| `--text-secondary` / `--text-muted` (`--ds-gray-900`) | `#4d4d4d` / `#666666` | Secondary text, nav links |
| `--text-faint` (`--ds-gray-700`) | `#8f8f8f` | Muted captions, eyebrows, table headers |
| `--accent` | `#0070f3` | Focus ring only (double ring: 2px white + 4px blue) |
| Rise dot/text | `#16a34a` / `#0a7f5a` | Dots and signed numbers only — no pastel fills |
| Fall dot/text | `#dc2626` (red `#ee0000` family) | Dots and signed numbers only |
| Caution dot/text | `#f5a623` / `#b45309` | Dots only |

Zero drop shadows on cards/tables. No gradients, no decorative color.
Status is shown as a 6px dot plus plain text — never a pastel pill flood.

## Typography & Geometry

- Real Geist fonts are bundled from the `geist` npm package
  (`@font-face` in `tokens.css`, variable woff2): **Geist Sans** for all UI
  text; **Geist Mono** only for numeric values (tabular-nums), ticker codes,
  and 11–12px uppercase eyebrows. Fallbacks are Inter/system only if the
  font files fail to load.
- Binary weights only — **never 700**: `600` headings only (page title
  26px, tracking −0.04em; section/card headings 16–17px, tracking −0.02em),
  `500` buttons/table headers/tickers/nav, `400` body and secondary copy.
- Geometry: cards/tables 8px radius, white on `#fafafa`, 1px `#ebebeb`
  hairline, zero shadows. Buttons/inputs 32px tall, 6px radius, 1px
  hairline, white fill (primary CTA `#171717` fill, white text). Top nav
  tabs are flat text with a `2px solid #171717` bottom underline on the
  active tab — no pill bubbles.
- **All** numbers — prices, ranks, scores, weights, percentages, counts —
  render in Geist Mono with `font-variant-numeric: tabular-nums`. Scores
  carry an explicit sign (`+2.76`, `−1.20`) at two decimals; weights at one
  decimal (`18.4%`); money as `₹2,750.00`.
- Headings and buttons use Title Case. Labels are concise inline text —
  no walls of prose inside cards.

## Copy & Content Rules

- Dates are human-formatted (`Dec 14, 2026`), never raw ISO timestamps.
  Raw ISO strings must never reach the DOM.
- Every async surface designs four states explicitly: **Loading** (layout-
  matched skeleton, not a spinner in a void), **Empty** (what it is, why it
  is empty, no dead end), **Pending** (what is being waited on and the exact
  next resolution date where one exists), and **Error** (what failed plus a
  Retry action).
- Context pills (flow justification, Kev catalysts) are read-only overlays;
  their tooltips say so. They never restyle the underlying score.

## Accessibility & Layout

- Native semantics: `<button>`, `<table>`, `<nav>`, `<main>`, labelled
  regions. Icon-only buttons carry `aria-label`. Tabs implement arrow-key
  navigation and `aria-selected`; drawers trap focus to their close button
  and close on Escape.
- WCAG AA contrast for all text on its background (muted `#666666` on white
  is 5.7:1 — the floor; never lighter for body copy).
- Zero horizontal clipping at 1280px and 1440px: tables stack full-width or
  use a wrapping grid that collapses to one column below 1100px; badges and
  drivers never truncate — they wrap within their cell, and table wrappers
  scroll only as a last resort with visible scroll affordance.

## Architecture

Results-only workstation: three top-level views (Predictions, Portfolio &
Screener, Accuracy Tracker) under a minimal top header. Data comes only
from the read-only `/dashboard/v2/live/*` endpoints. Every component lives
in its own PascalCase folder with `*.tsx`, `*.styles.ts` (typed class
maps), `*.types.ts`, `index.ts`, and colocated `tests/`.
