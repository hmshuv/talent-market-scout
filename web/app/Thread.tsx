import { useEffect, useRef, useState } from 'react'
import {
  type Ad,
  api,
  planFields,
  planSummary,
  plural,
  stages,
  liveNarration,
  traceRows,
  type AgentState,
  type TraceRow,
  type Recordings,
  type Pause,
  type Line,
} from './model'

export function Steps({ lines, pause, ended }: { lines: Line[]; pause?: Pause; ended: boolean }) {
  return (
    <ol className="steps" aria-label="Research progress">
      {stages(lines, pause, ended).map(({ name, state }) => (
        <li key={name} data-state={state} aria-current={state === 'active' ? 'step' : undefined}>
          {name}
          <span className="sr-only"> {state}</span>
        </li>
      ))}
    </ol>
  )
}

const time = (ms: number) =>
  new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(ms / 1000) + 's'
const STATE_WORDS: Record<TraceRow['state'], string> = {
  running: 'Running…',
  waiting: 'Waiting for you',
  done: 'Done',
  failed: 'Failed',
}

/** The logo's bars as the agent's presence: still, a gentle pulse while thinking, a sweep
 * while searching, settling into a chart when done. Transform and opacity only; the CSS gives
 * a static mark under prefers-reduced-motion. */
export function AgentMark({ state, size = 22 }: { state: AgentState; size?: number }) {
  return (
    <svg
      className="agent-mark"
      data-state={state}
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
    >
      <circle cx="16" cy="16" r="14" stroke="currentColor" strokeWidth="1.6" />
      {['M7 21v-6', 'M12 23V9', 'M17 26V13', 'M22 20v-8'].map((d, i) => (
        <path key={d} className="bar" style={{ '--i': i } as React.CSSProperties} d={d} />
      ))}
      <path d="M17 13l9-8m-5 0h5v5" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  )
}

/** What the agent is doing right now, in its own words, beside its mark. */
export function Narration({ lines, state }: { lines: Line[]; state: AgentState }) {
  const said = liveNarration(lines)
  if (!said.length) return null
  return (
    <div className="agent-say" aria-live="polite">
      <AgentMark state={state} />
      <ol>
        {said.map((s, i) => (
          <li key={i} className={s.reasoning ? 'reasoning' : undefined}>
            {s.text}
          </li>
        ))}
      </ol>
    </div>
  )
}

function Technical({ items }: { items: Line[] }) {
  if (!items.length) return null
  return (
    <details className="technical">
      <summary>Technical details</summary>
      {items.map((x, i) => (
        <div key={i} className="trace-detail">
          {x.event.replaceAll('_', ' ')}: {x.message}
          {x.latency_ms !== undefined && ' · ' + time(x.latency_ms)}
          {x.args != null && <pre>{JSON.stringify(x.args, null, 2)}</pre>}
        </div>
      ))}
    </details>
  )
}

export function Trace({
  lines,
  answers,
  working,
  count,
  sources,
}: {
  lines: Line[]
  answers: string[]
  working: boolean
  count: number
  sources: number
}) {
  const elapsed = Date.parse(lines.at(-1)?.at ?? '') - Date.parse(lines[0]?.at ?? '')
  const credits = lines.reduce((sum, item) => sum + (item.credits ?? 0), 0)
  return (
    <details className="trace">
      <summary>
        {working ? 'Working…' : 'Worked for ' + time(elapsed)}
        {sources > 0 && ' · ' + plural(sources, 'source')}
        {count > 0 && ' · ' + plural(count, 'posting')} · {plural(credits, 'job API call')}
      </summary>
      <ol>
        {traceRows(lines, answers).map((row) => (
          <li key={row.id} data-state={row.state}>
            <div className="flex justify-between">
              <strong>{row.label}</strong>
              <span>{row.ms !== undefined ? time(row.ms) : STATE_WORDS[row.state]}</span>
            </div>
            {row.says.map((s, i) => (
              <p key={i} className={s.reasoning ? 'reasoning' : undefined}>
                {s.text}
              </p>
            ))}
            {row.answer && <p className="answered">You answered: {row.answer}</p>}
            <Technical items={row.details} />
          </li>
        ))}
      </ol>
    </details>
  )
}

type Approval = Extract<Pause, { kind: 'approve_plan' }>
/** The ads a search found, linked to the original postings. */
export function AdList({ ads }: { ads: Ad[] }) {
  return (
    <ul className="ads">
      {ads.map((ad) => (
        <li key={ad.id}>
          {ad.url ? (
            <a href={ad.url} target="_blank" rel="noopener noreferrer">
              {ad.title}
            </a>
          ) : (
            ad.title
          )}
          {[ad.company, ad.location].filter(Boolean).map((part) => ' · ' + part)}
        </li>
      ))}
    </ul>
  )
}
/** Ads found, analysis failed: say so plainly, list them, and offer Retry analysis. */
export function AnalysisFailed({
  pause,
  busy,
  reply,
}: CardProps & { pause: Extract<Pause, { kind: 'analysis_failed' }> }) {
  return (
    <div role="alert" className="caution">
      <strong>{pause.payload.message}</strong>
      <p>{pause.payload.retry_note}</p>
      <button disabled={busy} type="button" onClick={() => reply('retry', 'Retry analysis')}>
        Retry analysis
      </button>{' '}
      <button disabled={busy} type="button" onClick={() => reply('stop', 'Stop')}>
        Stop
      </button>
      <details className="mt-4">
        <summary>Ads found ({pause.payload.ads.length})</summary>
        <AdList ads={pause.payload.ads} />
      </details>
    </div>
  )
}
type CardProps = {
  busy: boolean
  cancel: () => void
  reply: (value: unknown, label: string, remember?: boolean) => void
}
export function Question({
  pause,
  busy,
  cancel,
  reply,
}: CardProps & { pause: Extract<Pause, { kind: 'clarify' }> }) {
  const [remember, save] = useState(false)
  const questions = pause.payload.questions
  const [answers, set] = useState(questions.map(() => ''))
  function change(i: number, value: string) {
    set((old) => old.map((a, j) => (i === j ? value : a)))
  }
  return (
    <form
      className="pause"
      onSubmit={(e) => {
        e.preventDefault()
        reply(answers, answers.join(' · '), remember)
      }}
    >
      <h3 tabIndex={-1}>
        <AgentMark state="idle" size={20} />
        Scout<span className="sr-only"> needs your input</span>
      </h3>
      {questions.map((q, i) => (
        <fieldset key={i}>
          <legend>{q}</legend>
          <div className="flex flex-wrap gap-2 my-3">
            {(pause.payload.options?.[i] ?? []).map((a) => (
              <button
                className="chip"
                type="button"
                key={a}
                aria-pressed={answers[i] === a}
                onClick={() => change(i, a)}
              >
                {a}
              </button>
            ))}
          </div>
          <input
            name={'answer' + i}
            autoComplete="off"
            aria-label={q}
            placeholder="Or answer in your own words…"
            value={answers[i]}
            maxLength={250}
            required
            pattern=".*\S.*"
            onChange={(e) => change(i, e.target.value)}
          />
        </fieldset>
      ))}
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          name="remember"
          checked={remember}
          onChange={(e) => save(e.target.checked)}
        />{' '}
        Remember this
      </label>
      <div className="actions">
        <button className="primary" disabled={busy}>
          Continue
        </button>
        <button type="button" disabled={busy} onClick={cancel}>
          Cancel
        </button>
      </div>
    </form>
  )
}

export function PlanCard({
  pause,
  busy,
  cancel,
  reply,
  runId,
  alternative,
}: CardProps & {
  pause: Approval
  runId: string
  alternative: (title: string) => void
}) {
  const { plan } = pause.payload
  const [recordings, show] = useState(pause.payload.recordings)
  const [checking, check] = useState(false)
  const [revision, revise] = useState(0)
  const formRef = useRef<HTMLFormElement>(null)
  const [titles, set] = useState(plan.title_variants)
  const [draft, edit] = useState('')
  const [error, warn] = useState('')
  // Simple by default: the plan in one line; the fields only once the user chooses to edit.
  const [editing, setEditing] = useState(false)
  useEffect(() => {
    if (!pause.payload.recordings || !formRef.current) return
    if (!revision && titles === plan.title_variants) return
    let active = true
    const value = planFields(new FormData(formRef.current), titles)
    check(true)
    show(null)
    warn('')
    const timer = setTimeout(() => {
      api<{ recordings: Recordings }>('/runs/' + runId + '/recordings', {
        pause_id: pause.id,
        value,
      })
        .then((response) => {
          if (active) show(response.recordings)
        })
        .catch(() => {
          if (active) warn('Check your edits. We could not check the saved data for them.')
        })
        .finally(() => {
          if (active) check(false)
        })
    }, 250)
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [revision, titles, plan, pause, runId])
  function add() {
    const title = draft.trim()
    if (
      title &&
      titles.length < 3 &&
      !titles.some((t) => t.toLowerCase() === title.toLowerCase())
    ) {
      set([...titles, title])
      edit('')
      warn('')
    }
  }
  return (
    <form
      ref={formRef}
      onChange={(e) => {
        if (!(e.target instanceof HTMLInputElement && e.target.name === 'new-title'))
          revise((n) => n + 1)
      }}
      className="pause"
      onSubmit={(e) => {
        e.preventDefault()
        if (checking || recordings?.nothing_recorded) return
        if (draft.trim() || !titles.length)
          e.currentTarget.querySelector<HTMLInputElement>('[name=new-title]')?.focus()
        if (draft.trim()) return warn('Add the pending title or clear the field.')
        if (!titles.length) return warn('Add at least one job title.')
        const changes = planFields(new FormData(e.currentTarget), titles)
        reply(
          changes,
          'Approved · ' +
            titles.join(', ') +
            ' · ' +
            changes.location +
            ' · ' +
            changes.max_days_old +
            ' days',
        )
      }}
    >
      <h3 tabIndex={-1}>The agent needs your input</h3>
      <h4 className="pause-title">Search plan</h4>
      <p className="plan-line">
        {planSummary(editing ? { ...plan, title_variants: titles } : plan)}
      </p>
      {editing && <p className="muted">{plan.rationale}</p>}
      {pause.payload.sources_note && <p className="muted">{pause.payload.sources_note}</p>}
      {Object.entries(pause.payload.saved ?? {}).map(([key, value]) => (
        <p key={key}>
          {value} · From your saved preference ·{' '}
          <button
            type="button"
            disabled={busy}
            aria-label={'Remove saved preference ' + value}
            onClick={() => reply({ remove_default: key }, 'Removed ' + value)}
          >
            Remove
          </button>
        </p>
      ))}
      {/* Always mounted: a live region added together with its text is often not announced. */}
      <p role="status" className={checking ? undefined : 'sr-only'}>
        {checking ? 'Checking saved data…' : ''}
      </p>
      {/* Hidden, not unmounted: an unedited plan still submits its fields as they are. */}
      <div hidden={!editing}>
        <fieldset>
          <legend>Job titles, most specific first</legend>
          <div className="flex flex-wrap gap-2 mt-2">
            {titles.map((t) => (
              <button
                type="button"
                className="chip"
                aria-label={'Remove ' + t}
                key={t}
                onClick={() => set(titles.filter((x) => x !== t))}
              >
                {t} ×
              </button>
            ))}
          </div>
          {titles.length < 3 && (
            <div className="flex items-center gap-2 mt-2">
              <input
                name="new-title"
                aria-label="Additional job title"
                placeholder="Add a title, e.g. BI analyst…"
                autoComplete="off"
                maxLength={100}
                value={draft}
                onChange={(e) => {
                  edit(e.target.value)
                  if (!e.target.value.trim()) warn('') // the pending-title error no longer applies
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    add()
                  }
                }}
              />
              <button className="shrink-0 px-2" type="button" onClick={add}>
                Add
              </button>
            </div>
          )}
        </fieldset>
        <div className="grid grid-cols-2 gap-3 mt-4">
          <label>
            Place
            <input
              name="location"
              autoComplete="off"
              defaultValue={plan.location}
              maxLength={100}
              required
            />
          </label>
          <label>
            Search area
            <select name="scope" defaultValue={plan.location_scope}>
              {[
                ['city', 'This city'],
                ['region', 'This state or region'],
                ['country', 'The whole country'],
              ].map(([x, label]) => (
                <option value={x} key={x}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Country
            <select name="country" defaultValue={plan.country_code}>
              {(pause.payload.countries ?? []).map((c) => (
                <option value={c.code} key={c.code}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Posted in the last (days)
            <input
              name="days"
              autoComplete="off"
              inputMode="numeric"
              type="number"
              min={1}
              max={180}
              defaultValue={plan.max_days_old}
              required
            />
          </label>
          <label>
            Ads to read (about)
            <input
              name="target"
              autoComplete="off"
              inputMode="numeric"
              type="number"
              min={10}
              max={500}
              defaultValue={plan.target_postings}
              required
            />
          </label>
          <label className="flex gap-2 items-center">
            <input name="remote" type="checkbox" defaultChecked={plan.remote} /> Remote only
          </label>
        </div>
      </div>
      {recordings &&
        (recordings.nothing_recorded ? (
          <div role="alert" className="caution">
            <strong>We don’t have saved data for this search.</strong>
            <p>
              Live search isn’t available for this search right now. Edit the plan or open a
              saved search instead.
            </p>
            {!recordings.alternatives.length && <p>No similar saved searches.</p>}
            {recordings.alternatives.map((a) => (
              <button
                disabled={busy}
                type="button"
                key={a.text}
                onClick={() => alternative(a.text)}
              >
                {a.text}
              </button>
            ))}
          </div>
        ) : (
          <details className="mt-4" open={recordings.missing.length > 0}>
            <summary>
              {recordings.missing.length
                ? `Saved data covers ${recordings.recorded.length} of ${
                    recordings.recorded.length + recordings.missing.length
                  } searches in this plan`
                : 'Saved data covers every search in this plan'}
            </summary>
            {[
              ...recordings.recorded.map((r) => 'Saved · ' + r),
              ...recordings.missing.map((r) => 'Not saved · ' + r),
            ].map((r) => (
              <p key={r}>{r}</p>
            ))}
          </details>
        ))}
      {error && <p role="alert">{error}</p>}
      <div className="actions">
        <button
          disabled={busy || checking || recordings?.nothing_recorded || !!error}
          className="primary"
        >
          {editing ? 'Search with these changes' : 'Looks good'}
        </button>
        {!editing && (
          <button type="button" disabled={busy} onClick={() => setEditing(true)}>
            Edit
          </button>
        )}
        <button type="button" disabled={busy} onClick={cancel}>
          Cancel
        </button>
      </div>
    </form>
  )
}
