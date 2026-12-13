'use client'
import { useEffect, useRef, useState } from 'react'
import {
  api,
  MissingRecording,
  pauseLine,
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
import { ErrorBoundary, Modal } from './shared'

import { SearchComposer, Suggestions } from './Search'
import { Waves } from './Waves'
import { Icon, WorkspaceNav, Compare, Recent, type Panel } from './WorkspaceNav'
import { dashboard, rememberVisit, visits, type Visit } from './model'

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

function Workspace() {
  const [catalog, setCatalog] = useState(blank)
  const [panel, open] = useState<Panel>()
  const [recent, recents] = useState<Visit[]>([])
  const [conversation, discuss] = useState(false)
  // A finished run stays beside its chat; the user widens it to the full dashboard.
  const [wide, widen] = useState(false)
  const [loading, setLoading] = useState(true)
  const [turns, setTurns] = useState<Turn[]>([])
  // The server picks each run's mode: live when allowed and the search is not recorded.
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
    discuss(false)
    widen(false)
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
  async function preview(item: Sample, preserveUrl = false) {
    open(undefined)
    const original = new URL(location.href)
    reset()
    const gen = revision.current
    setSample(item)
    progress('Opening the saved brief…')
    if (!preserveUrl) history.replaceState(null, '', '?sample=' + item.id)
    else history.replaceState(null, '', original)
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
      const run = await api<{ id: string; mode: string }>('/runs', {
        request: text,
        previous: old,
        remember: remember && !refine,
      })
      save(false)
      setMode(run.mode)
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
    const initial = revision.current
    try {
      recents(visits(localStorage.getItem('scout-history')))
    } catch {
      /* Private browsing can disable storage. */
    }
    const savedRun =
      run && /^[a-f0-9]{32}$/.test(run) ? api<Result>('/runs/' + run) : Promise.resolve(null)
    const panel = url.searchParams.get('panel')

    Promise.all([api<Catalog>('/samples'), savedRun])
      .then(([c, stored]) => {
        if (ignore) return
        setCatalog(c)
        if (initial !== revision.current) return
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
          const home = c.samples.find((s) => s.title === 'Data Analyst, Bangalore') ?? c.samples[0]
          if (selected) void preview(selected, true)
          else if (url.searchParams.has('sample'))
            fail('That saved brief is unavailable. Start a new search.')
          else if (home && url.searchParams.has('dashboard')) void preview(home, true)
        }
      })
      .catch((e) => {
        if (!ignore && initial === revision.current) problem(e)
      })
      .finally(() => {
        if (ignore) return
        setLoading(false)
        if (panel === 'memory' || panel === 'samples' || panel === 'history' || panel === 'compare')
          panelState(panel)
      })
    return () => {
      ignore = true
      stream.current?.close()
    }
  }, [])
  useEffect(() => {
    const b = report?.brief
    if (!b || (!sample && !key)) return
    const row: Visit = {
      type: sample ? 'sample' : 'run',
      id: sample?.id ?? key,
      role: b.role,
      location: b.location,
    }
    try {
      const next = rememberVisit(visits(localStorage.getItem('scout-history')), row)
      recents(next)
      localStorage.setItem('scout-history', JSON.stringify(next))
    } catch {
      recents((old) => rememberVisit(old, row))
    }
  }, [report?.brief, sample, key])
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
  function panelState(value?: Panel) {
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
    try {
      localStorage.setItem('scout-theme', root.dataset.theme)
    } catch {
      /* Private browsing can disable storage. */
    }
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

  const full = dashboard({
    brief: !!report?.brief,
    busy,
    paused: !!pause,
    sample: !!sample,
    wide,
  })
  // Back to the chat beside the brief, with the composer ready for a follow-up.
  function chat() {
    widen(false)
    requestAnimationFrame(() => input.current?.focus())
  }
  function create(text = '') {
    reset()
    setDraft(text)
    requestAnimationFrame(() => input.current?.focus())
  }
  const searching = !loading && !report && !previous && (!sample || !!error)
  const welcome = searching && !key && !turns.length
  const [collapsed, collapse] = useState(false)
  useEffect(() => {
    if (!searching || busy || pause || panel) return
    function shortcut(e: KeyboardEvent) {
      if (
        (e.metaKey || e.ctrlKey) &&
        e.key.toLowerCase() === 'k' &&
        !document.querySelector('dialog[open]')
      ) {
        e.preventDefault()
        input.current?.focus()
        input.current?.select()
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [searching, busy, pause, panel])
  const threadView = (
    <section className="thread" aria-label="Conversation">
      {welcome ? (
        <>
          <h2 className="search-title">Who are you hiring?</h2>
          {!catalog.configured && (
            <p className="caution">
              Sample mode. Open a saved brief or configure model keys for new searches.
            </p>
          )}
        </>
      ) : (
        <>{key && <Steps lines={lines} pause={pause} ended={done || (!!error && !pause)} />}</>
      )}
      <div
        className="scroll"
        tabIndex={welcome ? undefined : 0}
        role="region"
        aria-label="Conversation history"
      >
        {sample && (
          <>
            <p className="bubble">{sample.title}</p>
            <h3>Saved analysis</h3>
            <p>
              Click any underlined number to see the job ads behind it. This brief uses saved data,
              so opening it costs nothing.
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
          className={done || (busy && liveNarration(lines).length) ? 'status sr-only' : 'status'}
        >
          {activity}
        </p>
        {done && !sample && report?.brief && (
          <>
            <h3>Brief ready</h3>
            <p>
              {report.brief.role}, {report.brief.location}. Select a figure in the brief to inspect
              the postings, ask a follow-up below, or open the full dashboard.
            </p>
            <button className="example" onClick={() => widen(true)}>
              Open dashboard <Icon name="dashboard" />
            </button>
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
                  if (rec) void preview(rec)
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

      {!pause && (!sample || !report) && (
        <SearchComposer
          input={input}
          busy={busy}
          draft={draft}
          change={setDraft}
          remember={remember}
          save={save}
          submit={() => void start(draft)}
          refine={refine ? report?.brief?.role + ', ' + report?.brief?.location : undefined}
        />
      )}
      {welcome && (
        <Suggestions
          items={gallery}
          choose={(text) => {
            setDraft(text)
            input.current?.focus()
          }}
          open={() => panelState('samples')}
          preview={(item) => void preview(item)}
        />
      )}
    </section>
  )
  return (
    <>
      <a href={searching ? '#research' : '#brief'} className="skip">
        {searching ? 'Skip to search' : 'Skip to brief'}
      </a>
      <div
        className={searching ? 'workspace research' : 'workspace'}
        data-collapsed={searching && collapsed}
      >
        <WorkspaceNav
          searching={searching}
          locked={busy || !!pause || loading}
          rows={recent}
          theme={theme}
          open={panelState}
          create={() => create()}
          live={catalog.live}
        />
        <main
          id="research"
          tabIndex={-1}
          className={
            searching
              ? welcome
                ? 'search-home'
                : 'search-chat'
              : full || loading || (sample && !error)
                ? 'full'
                : ''
          }
        >
          {searching ? (
            <>
              <header className="search-bar">
                <button
                  aria-label="Toggle sidebar"
                  aria-expanded={!collapsed}
                  onClick={() => collapse(!collapsed)}
                >
                  <Icon name="sidebar" />
                </button>
                <span>{welcome ? 'New search' : 'Market research'}</span>
                <span className="availability">
                  {catalog.live ? 'Live search enabled' : 'Replay mode'}
                </span>
                <Waves active={welcome} />
                <button aria-label="Toggle light or dark theme" onClick={theme}>
                  <Icon name="sun" />
                </button>
              </header>
              {threadView}
            </>
          ) : (
            !full && !loading && !sample && threadView
          )}
          {conversation && full && (
            <Modal
              title="Research thread"
              close={() => discuss(false)}
            >
              {threadView}
            </Modal>
          )}
          {!searching && (
            <section
              id="brief"
              aria-label="Market brief"
              tabIndex={-1}
              key={key || sample?.id || 'start'}
            >
              {loading ? (
                <p className="p-8" role="status">
                  Loading workspace…
                </p>
              ) : report || previous ? (
                <ErrorBoundary area="brief">
                  <ReportPanel
                    data={(report ?? previous)!}
                    sample={!!sample}
                    title={title}
                    onRefine={() =>
                      refine ? chat() : create(report?.brief?.role + ', ' + report?.brief?.location)
                    }
                    onThread={() => (sample ? discuss(true) : chat())}
                    live={mode === 'live'}
                    updating={!report}
                    view={sample ? undefined : { wide, toggle: () => (wide ? chat() : widen(true)) }}
                  />
                </ErrorBoundary>
              ) : (
                <p role="status" className="p-8">
                  Opening the saved brief…
                </p>
              )}
            </section>
          )}
        </main>
      </div>
      {panel && (
        <Modal
          title={
            {
              samples: 'Saved briefs',
              history: 'Run history',
              memory: 'Saved preferences',
              compare: 'Compare markets',
            }[panel]
          }
          close={() => panelState()}
        >
          {panel === 'history' ? (
            <>
              <p>Recently opened briefs on this browser</p>
              <Recent rows={recent} />
              {!recent.length ? (
                <p>No completed briefs yet.</p>
              ) : (
                <button
                  className="open-trace"
                  onClick={() => {
                    if (
                      !confirm(
                        'Clear the list of recent briefs from this browser? Your saved reports will stay available.',
                      )
                    )
                      return
                    try {
                      localStorage.removeItem('scout-history')
                    } catch {
                      /* Storage is unavailable in this browser. */
                    }
                    recents([])
                  }}
                >
                  Clear recent history
                </button>
              )}
            </>
          ) : panel === 'compare' ? (
            report?.brief ? (
              <Compare current={report} items={gallery.filter((s) => s.id !== sample?.id)} />
            ) : (
              <p>Open a saved brief or finish a search to compare markets.</p>
            )
          ) : panel === 'samples' ? (
            gallery.length ? (
              samples(gallery)
            ) : (
              <p className="muted">No saved searches yet.</p>
            )
          ) : (
            <Preferences />
          )}
        </Modal>
      )}
    </>
  )
}
