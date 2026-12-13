import { useEffect, useState } from 'react'
import { api, type Report, type Sample, type Visit } from './model'

const paths = {
  pause: 'M8 5v14M16 5v14',
  play: 'M6 4v16l13-8Z',
  send: 'M12 20V4m-7 7 7-7 7 7',
  open: 'M5 19 18 6M7 6h11v11',
  right: 'M3 12h17m-6-6 6 6-6 6',
  sidebar: 'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M9 3v18',
  sun: 'M12 8a4 4 0 1 0 .01 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
  chat: 'M21 12a9 9 0 0 1-13 8l-5 1 1-5a9 9 0 1 1 17-4Z',
  dashboard: 'M3 3H10V11H3Z M14 3H21V8H14Z M14 12H21V21H14Z M3 15H10V21H3Z',
  plus: 'M12 5V19M5 12H19',
  folder: 'M2 6Q2 4 4 4H10L13 7H20Q22 7 22 9V18Q22 20 20 20H4Q2 20 2 18Z',
  history: 'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M12 6V12L16 14',
  export: 'M12 3V16M7 11L12 16L17 11M4 15V20H20V15',
  filter: 'M4 8H9M13 8H20M4 16H13M17 16H20M9 5V11H13V5ZM13 13V19H17V13Z',
  compare: 'M3 7H21L16 2M21 17H3L8 22',
  doc: 'M5 3H15L20 8V21H5ZM9 12H16M9 16H15M14 3V9H20',
  theme: 'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M12 2V22M15 5V19M18 6V18',
  menu: 'M3 5H21M3 12H21M3 19H21',
}
export function Icon({ name }: { name: keyof typeof paths }) {
  return (
    <svg
      aria-hidden="true"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinejoin="round"
      strokeLinecap="round"
    >
      <path d={paths[name]} />
    </svg>
  )
}
export type Panel = 'memory' | 'samples' | 'history' | 'compare'
export function Recent({ rows }: { rows: Visit[] }) {
  return rows.map((row) => (
    <a className="visit" key={row.id} href={'?' + row.type + '=' + row.id}>
      <Icon name="chat" />
      <span>
        {row.role}
        <small>{row.location}</small>
      </span>
    </a>
  ))
}

export function WorkspaceNav({
  searching,
  locked,
  rows,
  open,
  theme,
  create,
  live,
}: {
  searching: boolean
  locked: boolean
  rows: Visit[]
  open: (p: Panel) => void
  theme: () => void
  create: () => void
  live: boolean
}) {
  const [expanded, toggle] = useState(false)
  function select(p: Panel) {
    toggle(false)
    open(p)
  }
  return (
    <aside className="sidebar">
      <div className="identity">
        <h1>
          <a href="/">
            <svg width="22" height="28" viewBox="0 0 22 28" aria-hidden="true">
              <path fill="currentColor" d="M1 27V17l5-3v10zm7 0V11l5-3v16zm7 0V5l5-3v22z" />
            </svg>
            Talent Market Scout
          </a>
        </h1>
        <button
          className="mobile-new"
          disabled={locked}
          onClick={() => {
            toggle(false)
            create()
          }}
        >
          <Icon name="plus" />
          New search
        </button>
        <button
          className="mobile-menu"
          aria-label="Workspace menu"
          aria-expanded={expanded}
          onClick={() => toggle(!expanded)}
        >
          <Icon name="menu" />
        </button>
      </div>
      <div className="rail" data-open={expanded}>
        <button
          className="primary new"
          disabled={locked}
          onClick={() => {
            toggle(false)
            create()
          }}
        >
          <Icon name="plus" />
          New search{searching && <kbd>⌘ K</kbd>}
        </button>
        <nav aria-label="Workspace">
          <a
            className={searching ? '' : 'current'}
            href="/?dashboard"
            aria-current={searching ? undefined : 'page'}
          >
            <Icon name="dashboard" />
            Dashboard
          </a>
          <button disabled={locked} onClick={() => select('samples')}>
            <Icon name="folder" />
            Saved briefs
          </button>
          <button onClick={() => select('compare')}>
            <Icon name="compare" />
            Compare markets
          </button>
          <button onClick={() => select('history')}>
            <Icon name="history" />
            Run history
          </button>
        </nav>
        {rows.length > 0 && (
          <div className="recent">
            <h2>Recent searches</h2>
            <Recent rows={rows.slice(0, 4)} />
          </div>
        )}
        <div className="rail-foot">
          <button onClick={() => select('memory')}>
            <Icon name="filter" />
            Preferences
          </button>
          <div className="mode-row">
            <span>{live ? 'Live search enabled' : 'Replay mode'}</span>
            <button aria-label="Toggle light or dark theme" onClick={theme}>
              <Icon name="theme" />
            </button>
          </div>
        </div>
      </div>
    </aside>
  )
}

/** Fetch only the comparison partner, and only after opening Compare markets. */
export function Compare({ current, items }: { current: Report; items: Sample[] }) {
  // Prefer the same role in another market when the gallery has one.
  const [id, choose] = useState(
    items.find((item) => item.title.startsWith(current.brief?.role + ','))?.id ?? items[0]?.id,
  )
  const [other, set] = useState<Report>()
  const [error, fail] = useState(false)
  useEffect(() => {
    if (!id) return
    let stale = false
    api<Report>('/samples/' + id)
      .then((data) => {
        if (!stale) set(data)
      })
      .catch(() => {
        if (!stale) fail(true)
      })
    return () => {
      stale = true
    }
  }, [id])
  if (!id) return <p>No other saved markets are available.</p>
  const label = (r: Report) => r.brief?.role + ', ' + r.brief?.location
  const values = (r: Report) => [
    r.metrics.demand.relevant_count,
    r.metrics.demand.unique_employers,
    r.fresh,
    r.pay_strip?.marks[2].value,
    r.skill_chart?.bars[0]?.label,
    r.brief?.hiring_outlook.label,
  ]
  const left = values(current)
  const right = other ? values(other) : []
  return (
    <>
      <label>
        Compare {label(current)} with
        <select
          value={id}
          onChange={(e) => {
            choose(e.target.value)
            set(undefined)
            fail(false)
          }}
        >
          {items.map((s) => (
            <option key={s.id} value={s.id}>
              {s.title}
            </option>
          ))}
        </select>
      </label>
      {error ? (
        <p role="alert">Couldn’t load that market. Choose another saved brief.</p>
      ) : other ? (
        <>
          <table className="comparison">
            <thead>
              <tr>
                <th>Measure</th>
                <th>{label(current)}</th>
                <th>{label(other)}</th>
              </tr>
            </thead>
            <tbody>
              {[
                'Ads analysed',
                'Employers',
                'Within 14 days',
                'Median pay',
                'Top skill',
                'Outlook',
              ].map((key, i) => (
                <tr key={key}>
                  <th scope="row">{key}</th>
                  <td>{left[i] ?? 'Unavailable'}</td>
                  <td>{right[i] ?? 'Unavailable'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <small>
            These samples can differ in date, sources, currency and pay period. Ad counts describe
            the samples only.
          </small>
          <a className="recording" href={'?sample=' + id}>
            Open {label(other)}
          </a>
        </>
      ) : (
        <p role="status">Loading comparison…</p>
      )}
    </>
  )
}
