'use client'
import { useEffect, useRef, useState } from 'react'
import {
  api,
  MissingRecording,
  pauseLine,
  plural,
  preferenceLabel,
  reportTitle,
  sampleLine,
  thread,
  agentState,
  liveNarration,
  pauseAnswers,
  type Catalog,
  type EventData,
  type Line,
  type Pause,
  type Report,
  type Result,
  type Sample,
} from './model'
import {
  Steps,
  Question,
  PlanCard,
  Trace,
  AnalysisFailed,
  AdList,
  AgentMark,
  Narration,
} from './Thread'
import dynamic from 'next/dynamic'
const ReportPanel = dynamic(() => import('./Report').then((m) => m.ReportPanel), {
  loading: () => (
    <p role="status" className="p-8">
      Preparing the brief…
    </p>
  ),
})
import { ErrorBoundary, Mark, Modal } from './shared'

type Turn = { user?: string; agent?: string }
type Prefs = Record<string, Record<string, string | string[]>>
const message = (e: unknown) =>
  e instanceof Error ? e.message : 'Check your connection and try again.'
const blank: Catalog = { samples: [], live: false, configured: false }

function Preferences() {
  const [profile, change] = useState<Prefs>()
  const [error, fail] = useState('')
  const read = (method = 'GET', path = '/prefs') =>
    api<Prefs>(path, undefined, method)
      .then(change)
      .catch((e) => fail(message(e)))
  useEffect(() => {
    void read()
  }, [])
  return (
    <>
      <p>Only explicit preferences fill in missing details. You still confirm ambiguous terms.</p>
      {error && <p role="alert">{error}</p>}
      {profile
        ? Object.entries(profile).map(([name, values]) => (
            <section key={name}>
              <h3>{name === 'prefs' ? 'Defaults' : 'Previous answers'}</h3>
              {Object.entries(values).length ? (
                Object.entries(values).map(([k, v]) => (
                  <p key={k}>
                    {preferenceLabel(name, k, v)} ·{' '}
                    <button
                      aria-label={'Delete ' + preferenceLabel(name, k, v)}
                      onClick={() => {
                        if (confirm('Delete “' + preferenceLabel(name, k, v) + '”?'))
                          void read('DELETE', '/prefs/' + name + '?key=' + encodeURIComponent(k))
                      }}
                    >
                      Delete
                    </button>
                  </p>
                ))
              ) : (
                <p className="muted">Nothing saved yet.</p>
              )}
            </section>
          ))
        : 'Loading…'}
      <button
        className="primary mt-6"
        onClick={() => {
          if (confirm('Clear all saved defaults and previous answers for this browser?'))
            void read('DELETE')
        }}
      >
        Reset memory
      </button>
    </>
  )
}

export default function Page() {
  return (
    <ErrorBoundary area="workspace">
      <Workspace />
    </ErrorBoundary>
  )
}

/** The owner's passcode unlocks live search in this browser only (a signed 12-hour cookie). */
function OwnerAccess({ live, changed }: { live: boolean; changed: () => void }) {
  const [error, fail] = useState('')
  const [sending, send] = useState(false)
  async function act(body?: { passcode: string }) {
    send(true)
    fail('')
    try {
      await api('/owner', body, body ? 'POST' : 'DELETE')
      changed()
    } catch (e) {
      fail(message(e))
    } finally {
      send(false)
    }
  }
  if (live)
    return (
      <>
        <p>Live search is on in this browser for up to 12 hours.</p>
        <button disabled={sending} onClick={() => void act()}>
          Turn off live search
        </button>
      </>
    )
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        const field = e.currentTarget.elements.namedItem('passcode') as HTMLInputElement
        void act({ passcode: field.value })
      }}
    >
      <label htmlFor="passcode">Passcode</label>
      <input
        id="passcode"
        name="passcode"
        type="password"
        autoComplete="current-password"
        maxLength={200}
        required
      />
      {error && <p role="alert">{error}</p>}
      <button disabled={sending}>Unlock</button>
    </form>
  )
}

function Workspace() {
  const [catalog, setCatalog] = useState(blank)
  const [panel, open] = useState<'samples' | 'memory' | 'owner'>()
  const [turns, setTurns] = useState<Turn[]>([])
  const [mode, setMode] = useState('replay')
  const [sample, setSample] = useState<Sample>()
  const [report, setReport] = useState<Report>()
  // The brief being refined: shown dimmed until the follow-up's first figures arrive.
  const [previous, keep] = useState<Report>()
  const [pause, ask] = useState<Pause>()
  const [busy, work] = useState(false)
  const [lines, trace] = useState<Line[]>([])
  const [activity, progress] = useState('')
  const [count, fetched] = useState(0)
  const [stop, finish] = useState<Result['stop']>()
  const [error, fail] = useState('')
  const [key, id] = useState('')
  const [draft, setDraft] = useState('')
  const stream = useRef<EventSource | null>(null)
  const end = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const offset = useRef('0')
  const revision = useRef(0)
  const done = !!report?.brief || !!stop
  const presence = agentState(lines, busy, !!report?.brief && !busy)
  const refine = !!key && !!report?.brief
  const [scope, setScope] = useState('')
  const [remember, save] = useState(false)
  const title = reportTitle(sample?.title, scope)
  function reset() {
    revision.current++
    stream.current?.close()
    offset.current = '0'
    setScope('')
    save(false)
    id('')
    setSample(undefined)
    setTurns([])
    ask(undefined)
    setReport(undefined)
    keep(undefined)
    work(false)
    progress('')
    fetched(0)
    trace([])
    finish(undefined)
    fail('')
    setDraft('')
    history.replaceState(null, '', '/')
  }
  function problem(e: unknown) {
    fail(message(e))
    keep(undefined)
    work(false)
    progress('')
  }
  async function preview(item: Sample) {
    open(undefined)
    reset()
    const gen = revision.current
    setSample(item)
    progress('Opening the saved brief…')
    history.replaceState(null, '', '?sample=' + item.id)
    try {
      const next = await api<Report>('/samples/' + item.id)
      if (gen === revision.current) {
        setReport(next)
        trace(next.trace ?? [])
        progress('')
      }
    } catch (e) {
      if (gen === revision.current) problem(e)
    }
  }
  async function result(run: string) {
    const gen = revision.current
    try {
      const data = await api<Result>('/runs/' + run)
      if (gen !== revision.current) return
      if (data.stop) finish(data.stop)
      else if (data.brief) setReport(data)
      else throw new Error('This run has ended. Start another search.')
      keep(undefined)
      trace(data.trace)
      // The status region announces the outcome; clearing it would leave silence.
      progress(data.stop ? 'Search stopped.' : 'Brief ready.')
      work(false)
    } catch (e) {
      if (gen === revision.current) problem(e)
    }
  }
  function listen(run: string) {
    stream.current?.close()
    const gen = revision.current
    const source = new EventSource('/runs/' + run + '/events?after=' + offset.current)
    stream.current = source
    source.onmessage = (e) => {
      if (gen !== revision.current) return
      offset.current = e.lastEventId
      const data: EventData = JSON.parse(e.data)
      switch (data.type) {
        case 'progress':
          progress(data.message)
          break
        case 'trace':
          trace((old) => [...old, data])
          break
        case 'parsed':
          setScope(data.title)
          break
        case 'fetched':
          fetched(data.count)
          break
        case 'metrics':
          setReport(data)
          keep(undefined)
          break
        case 'pause':
          source.close()
          setScope(data.title)
          ask(data)
          work(false)
          progress('')
          break
        case 'failed':
          source.close()
          problem(new Error(data.message))
          break
        case 'complete':
          source.close()
          void result(run)
          break
        case 'cancelled':
          source.close()
          reset()
      }
    }
    source.onerror = () => {
      if (gen !== revision.current) return
      if (source.readyState === EventSource.CLOSED)
        problem(new Error('The stream closed. Reload to recover the run.'))
      else progress('Reconnecting…')
    }
  }
  async function start(text: string) {
    if (busy) return
    if (!text.trim()) {
      fail('Enter a role or a location.')
      input.current?.focus()
      return
    }
    const exact = catalog.samples.find((s) => s.title.toLowerCase() === text.trim().toLowerCase())
    if (!catalog.configured && exact) {
      void preview(exact)
      return
    }
    const old = refine ? key : undefined
    const historyTurns = refine ? turns : []
    const shown = refine ? report : undefined
    reset()
    keep(shown)
    work(true)
    progress('Reading the request…')
    setTurns([...historyTurns, { user: text }])
    try {
      const run = await api<{ id: string }>('/runs', {
        request: text,
        mode,
        previous: old,
        remember: remember && !refine,
      })
      save(false)
      id(run.id)
      history.replaceState(null, '', '?run=' + run.id)
      listen(run.id)
    } catch (e) {
      problem(e)
      setDraft(text)
    }
  }
  async function answer(value: unknown, label: string, alt?: string, keep = false) {
    if (!pause || busy) return
    fail('')
    work(true)
    try {
      await api('/runs/' + key + '/resume', {
        pause_id: pause.id,
        value,
        remember: keep,
      })
      if (value === 'cancel') {
        reset()
        if (alt) {
          const item = catalog.samples.find((s) => s.title === alt)
          if (item) void preview(item)
          else void start(alt)
        }
        return
      }
      setTurns((t) => [...t, { agent: pauseLine(pause) }, { user: label }])
      ask(undefined)
      progress('Continuing…')
      listen(key)
    } catch (e) {
      if (e instanceof MissingRecording && pause.kind === 'approve_plan') {
        ask({ ...pause, payload: { ...pause.payload, recordings: e.check } })
        work(false)
      } else problem(e)
    }
  }
  useEffect(() => {
    let ignore = false
    const url = new URL(location.href)
    const run = url.searchParams.get('run')
    const savedRun =
      run && /^[a-f0-9]{32}$/.test(run) ? api<Result>('/runs/' + run) : Promise.resolve(null)
    const panel = url.searchParams.get('panel')
    if (panel === 'memory' || panel === 'samples') open(panel)
    Promise.all([api<Catalog>('/samples'), savedRun])
      .then(([c, stored]) => {
        if (ignore) return
        setCatalog(c)
        if (run && stored) {
          id(run)
          work(true)
          const saved = stored
          if (ignore) return
          setMode(saved.mode)
          setTurns(thread(saved.history))
          setScope(saved.title ?? '')
          if (saved.pause) {
            setScope(saved.pause.title)
            ask(saved.pause)
            trace(saved.trace)
            offset.current = String(saved.cursor)
            work(false)
          } else if (saved.status === 'complete') {
            trace(saved.trace)
            work(false)
            if (saved.stop) finish(saved.stop)
            else setReport(saved)
          } else if (saved.status === 'running') {
            trace(saved.trace)
            offset.current = String(saved.cursor)
            if (saved.partial) setReport(saved.partial)
            listen(run)
          } else problem(new Error('This search has ended. Start a new search.'))
        } else {
          const selected = c.samples.find((s) => s.id === url.searchParams.get('sample'))
          if (selected) void preview(selected)
        }
      })
      .catch((e) => {
        if (!ignore) problem(e)
      })
    return () => {
      ignore = true
      stream.current?.close()
    }
  }, [])
  useEffect(() => {
    if (pause || error) {
      const target = document.querySelector<HTMLElement>(error ? '[role=alert]' : '.pause h3')
      target?.focus({ preventScroll: true })
      target?.scrollIntoView({ block: 'nearest' })
    } else if (turns.length) end.current?.scrollIntoView({ block: 'nearest' })
  }, [pause, turns, done, error])
  useEffect(() => {
    if (!draft && !pause) return
    function warn(e: BeforeUnloadEvent) {
      e.preventDefault()
      e.returnValue = true
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [!!draft, !!pause])
  function panelState(value?: 'samples' | 'memory' | 'owner') {
    const target = new URL(location.href)
    if (value) target.searchParams.set('panel', value)
    else target.searchParams.delete('panel')
    history.replaceState(null, '', target)
    open(value)
  }
  function theme() {
    const root = document.documentElement
    const dark = getComputedStyle(root).colorScheme === 'dark'
    root.dataset.theme = dark ? 'light' : 'dark'
    localStorage.setItem('scout-theme', root.dataset.theme)
    document
      .querySelectorAll('meta[name=theme-color]')
      .forEach((m) => m.setAttribute('content', dark ? '#f4f2ed' : '#121715'))
  }
  const gallery = catalog.samples.toSorted(
    (a, b) =>
      Number(b.title === 'Data Analyst, Bangalore') - Number(a.title === 'Data Analyst, Bangalore'),
  )
  const samples = (items: Sample[]) =>
    items.map((item) => (
      <a
        key={item.id}
        className="recording"
        href={'?sample=' + item.id}
        onClick={(e) => {
          if (e.ctrlKey || e.metaKey || e.shiftKey) return
          e.preventDefault()
          void preview(item)
        }}
      >
        {item.title}
        <span>
          {sampleLine(item) || 'saved search'} <span aria-hidden="true">↗</span>
        </span>
      </a>
    ))
  const props = {
    busy,
    cancel: () => answer('cancel', ''),
    reply: (value: unknown, label: string, keep?: boolean) => answer(value, label, undefined, keep),
  }
  return (
    <>
      <a href="#brief" className="skip">
        Skip to brief
      </a>
      <header>
        <h1 className="sr-only">Talent Market Scout</h1>
        <a
          href="/"
          translate="no"
          className="brand"
          aria-disabled={busy || undefined}
          onClick={(e) => {
            if (e.ctrlKey || e.metaKey || e.shiftKey) return
            e.preventDefault()
            if (!busy && (!pause || confirm('Leave this paused search?'))) reset()
          }}
        >
          {key ? <AgentMark state={presence} size={32} /> : <Mark />}
          Talent Market Scout
        </a>
        {catalog.live ? (
          <select
            name="mode"
            aria-label="Job source mode"
            disabled={!!key || busy}
            value={mode}
            onChange={(e) => setMode(e.target.value)}
          >
            <option value="replay">Saved data</option>
            <option value="live">Live data · JSearch</option>
          </select>
        ) : (
          <span className="mode">Saved data</span>
        )}
        <nav>
          <button className="linkish" onClick={() => panelState('owner')}>
            Owner access
          </button>
          <button disabled={busy || !!pause} onClick={() => panelState('samples')}>
            Sample runs
          </button>
          <button onClick={() => panelState('memory')}>Saved preferences</button>
          <button className="square" onClick={theme} aria-label="Toggle light or dark theme">
            <svg width="19" height="19" viewBox="0 0 20 20" aria-hidden="true">
              <circle cx="10" cy="10" r="8" stroke="currentColor" fill="none" strokeWidth="1.6" />
              <path d="M10 2a8 8 0 0 0 0 16z" fill="currentColor" />
            </svg>
          </button>
        </nav>
      </header>
      <main>
        <section className="thread" aria-label="Conversation">
          <div className="rowhead">
            <h2 className="caption thread-head">Research thread</h2>
            <button
              disabled={busy}
              onClick={() => {
                if (pause) {
                  if (confirm('Leave this paused search?')) void answer('cancel', '')
                } else {
                  reset()
                  input.current?.focus()
                }
              }}
            >
              <span aria-hidden="true">＋</span> New search
            </button>
          </div>
          {key && <Steps lines={lines} pause={pause} ended={done || (!!error && !pause)} />}
          <div className="scroll" tabIndex={0} role="region" aria-label="Conversation history">
            {!turns.length && !key && !sample && (
              <>
                <h2 className="intro">Who are you hiring?</h2>
                <p>
                  Tell Scout the role and market. Review the searches before any jobs are fetched.
                </p>
                {!catalog.configured && gallery.length > 0 && (
                  <p className="caution">
                    Sample mode. Open a report without keys, or configure the model keys for new
                    searches.
                  </p>
                )}
                <h2 className="caption">Try a request</h2>
                {[
                  'Data Analyst, Bangalore',
                  'Analyst, Bangalore',
                  'AI Engineer remote intern + PPO',
                ].map((s) => (
                  <button
                    key={s}
                    className="example"
                    onClick={() => {
                      setDraft(s)
                      input.current?.focus()
                    }}
                  >
                    {s} <span aria-hidden="true">↗</span>
                  </button>
                ))}
              </>
            )}
            {sample && (
              <>
                <p className="bubble">{sample.title}</p>
                <h3>Saved analysis</h3>
                <p>
                  Click any underlined number to see the job ads behind it. This brief uses saved
                  data, so opening it costs nothing.
                </p>
                {gallery.length > 1 && <h3>Other saved searches</h3>}
                {samples(gallery.filter((s) => s.id !== sample.id).slice(0, 4))}
              </>
            )}
            {turns.map((t, i) =>
              t.user ? (
                <p key={i} className="bubble">
                  {t.user}
                </p>
              ) : (
                <div key={i} className="agent-turn">
                  <AgentMark state="idle" size={20} />
                  <p className="agent">{t.agent}</p>
                </div>
              ),
            )}
            {pause?.kind === 'clarify' && <Question key={pause.id} pause={pause} {...props} />}
            {pause?.kind === 'analysis_failed' && (
              <AnalysisFailed key={pause.id} pause={pause} {...props} />
            )}
            {pause?.kind === 'approve_plan' && (
              <PlanCard
                runId={key}
                key={pause.id}
                pause={pause}
                {...props}
                alternative={(s) => answer('cancel', '', s)}
              />
            )}
            {!!lines.length && (
              <Trace
                lines={lines}
                answers={pauseAnswers(turns)}
                working={busy}
                count={count || report?.metrics.demand.relevant_count || 0}
                sources={Object.keys(report?.brief?.run_notes.source_split ?? {}).length}
              />
            )}
            {busy && <Narration lines={lines} state={presence} />}
            {/* While the agent narrates, this line is for screen readers only: no echo. */}
            <p
              role="status"
              className={
                done || (busy && liveNarration(lines).length) ? 'status sr-only' : 'status'
              }
            >
              {activity}
            </p>
            {done && !sample && report?.brief && (
              <>
                <h3>Brief ready</h3>
                <p>
                  {report.brief.role}, {report.brief.location}. Select a figure in the brief to
                  inspect the postings.
                </p>
              </>
            )}
            {stop && (
              <>
                <p>{stop.message}</p>
                {stop.understood.map((t) => (
                  <p key={t}>{t}</p>
                ))}
                {!!stop.ads?.length && (
                  <details>
                    <summary>Ads found ({stop.ads.length})</summary>
                    <AdList ads={stop.ads} />
                  </details>
                )}
                {stop.missing.map((t) => (
                  <p key={t}>{t}</p>
                ))}
                {!stop.example_requests.length && <p>No similar saved searches.</p>}
                {stop.example_requests.map((s) => (
                  <button
                    className="example"
                    key={s}
                    onClick={() => {
                      const rec = gallery.find((i) => i.title === s)
                      if (mode === 'replay' && rec) void preview(rec)
                      else void start(s)
                    }}
                  >
                    {s}
                  </button>
                ))}
              </>
            )}
            {error && (
              <div role="alert" tabIndex={-1} className="caution">
                {error}
                <button onClick={() => panelState('samples')}>Open sample runs</button>
              </div>
            )}
            <div ref={end} />
          </div>
          {!pause && (
            <form
              className="composer"
              onSubmit={(e) => {
                e.preventDefault()
                void start(draft)
              }}
            >
              <label htmlFor="prompt">
                {refine
                  ? 'Refine · ' + report?.brief?.role + ', ' + report?.brief?.location
                  : 'Hiring request'}
              </label>
              <div>
                <textarea
                  ref={input}
                  id="prompt"
                  name="request"
                  autoComplete="off"
                  rows={2}
                  maxLength={800}
                  required
                  placeholder={
                    refine ? 'Try “Only remote roles”…' : 'Try “Data Analyst, Bangalore”…'
                  }
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault()
                      e.currentTarget.form?.requestSubmit()
                    }
                  }}
                />
                <button className="primary" disabled={busy} aria-busy={busy}>
                  {busy ? 'Working…' : refine ? 'Run follow-up' : 'Run search'}{' '}
                  <span aria-hidden="true">↑</span>
                </button>
              </div>
              {!refine && (
                <label className="flex gap-2 items-center">
                  <input
                    type="checkbox"
                    name="remember"
                    checked={remember}
                    onChange={(e) => save(e.target.checked)}
                  />{' '}
                  Remember this
                </label>
              )}
            </form>
          )}
        </section>
        <section
          id="brief"
          aria-label="Market brief"
          tabIndex={-1}
          key={key || sample?.id || 'start'}
        >
          {report || previous ? (
            <ErrorBoundary area="brief">
              <ReportPanel
                data={(report ?? previous)!}
                sample={!!sample}
                title={title}
                live={mode === 'live'}
                updating={!report}
              />
            </ErrorBoundary>
          ) : (
            <article className="report">
              <div className="reportbar">
                {key ? 'Market brief · ' + (stop ? 'Stopped' : 'Drafting…') : 'Saved markets'}
              </div>
              {key || sample ? (
                <>
                  <h2 className="headline">{title}</h2>
                  <p>{stop?.message ?? (pause ? 'Waiting for your input.' : activity)}</p>
                  {count > 0 && <p>{plural(count, 'posting')} collected</p>}
                  {!stop && (
                    <div className="placeholder">
                      {[
                        'Hiring outlook',
                        'Demand and employers',
                        'Pay and skills',
                        'Ad recommendations',
                      ].map((t) => (
                        <p className="head" key={t}>
                          {t}
                        </p>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <>
                  <h2 className="headline">Explore a market brief</h2>
                  <p>Open a saved search to see pay, skills and employers. No keys required.</p>
                  <section className="library">
                    {gallery.length ? (
                      samples(gallery)
                    ) : (
                      <p className="muted">
                        No saved searches yet. Run a search to create the first one.
                      </p>
                    )}
                  </section>
                </>
              )}
            </article>
          )}
        </section>
      </main>
      {panel && (
        <Modal
          title={
            panel === 'samples'
              ? 'Sample runs'
              : panel === 'owner'
                ? 'Owner access'
                : 'Saved preferences'
          }
          close={() => panelState()}
        >
          {panel === 'samples' ? (
            gallery.length ? (
              samples(gallery)
            ) : (
              <p className="muted">No saved searches yet.</p>
            )
          ) : panel === 'owner' ? (
            <OwnerAccess
              live={catalog.live}
              changed={() =>
                void api<Catalog>('/samples').then((c) => {
                  setCatalog(c)
                  if (!c.live) setMode('replay')
                })
              }
            />
          ) : (
            <Preferences />
          )}
        </Modal>
      )}
    </>
  )
}
