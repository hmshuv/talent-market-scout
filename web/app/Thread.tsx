import { useState } from 'react'
import { stages, suggestions, type Pause, type Line } from './model'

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
export function Trace({
  lines,
  working,
  count,
  sources,
}: {
  lines: Line[]
  working: boolean
  count: number
  sources: number
}) {
  const groups = new Map<string, Line[]>()
  for (const line of lines) {
    if (!groups.has(line.invocation)) groups.set(line.invocation, [])
    groups.get(line.invocation)!.push(line)
  }
  const elapsed = Date.parse(lines.at(-1)?.at ?? '') - Date.parse(lines[0]?.at ?? '')
  const credits = lines.reduce((sum, item) => sum + (item.credits ?? 0), 0)
  return (
    <details className="trace">
      <summary>
        {working ? 'Working…' : 'Worked for ' + time(elapsed)}
        {sources > 0 && ' · ' + sources + ' sources'}
        {count > 0 && ' · ' + count + ' postings'} · {credits} API credits
      </summary>
      <ol>
        {[...groups].map(([id, items]) => {
          const end = items.find((i) => i.event === 'finish')
          return (
            <li key={id}>
              <div className="flex justify-between">
                <strong>{items[0].node.replaceAll('_', ' ')}</strong>
                <span>
                  {end?.status === 'paused'
                    ? 'Waiting for input'
                    : end
                      ? time(end.latency_ms!)
                      : 'Running…'}
                </span>
              </div>
              {items
                .filter((x) => !['start', 'finish', 'tool_latency'].includes(x.event))
                .map((x, i) => (
                  <div key={i} className={x.model ? 'tag' : 'trace-detail'}>
                    {x.message} {x.latency_ms !== undefined && time(x.latency_ms)}
                    {x.args != null && <pre>{JSON.stringify(x.args, null, 2)}</pre>}
                  </div>
                ))}
            </li>
          )
        })}
      </ol>
    </details>
  )
}

type Approval = Extract<Pause, { kind: 'approve_plan' }>
type CardProps = {
  busy: boolean
  cancel: () => void
  reply: (value: unknown, label: string) => void
}
export function Question({
  pause,
  busy,
  cancel,
  reply,
}: CardProps & { pause: Extract<Pause, { kind: 'clarify' }> }) {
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
        reply(answers, answers.join(' · '))
      }}
    >
      <h3 tabIndex={-1}>The agent needs your input</h3>
      {questions.map((q, i) => (
        <fieldset key={i}>
          <legend>{q}</legend>
          <div className="flex flex-wrap gap-2 my-3">
            {suggestions(q, pause.topics[i]).map((a) => (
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
  alternative,
}: CardProps & { pause: Approval; alternative: (title: string) => void }) {
  const { plan, recordings } = pause.payload
  const [titles, set] = useState(plan.title_variants)
  const [draft, edit] = useState('')
  const [error, warn] = useState('')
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
      className="pause"
      onSubmit={(e) => {
        e.preventDefault()
        if (draft.trim() || !titles.length)
          e.currentTarget.querySelector<HTMLInputElement>('[name=new-title]')?.focus()
        if (draft.trim()) return warn('Add the pending title or clear the field.')
        if (!titles.length) return warn('Add at least one job title.')
        const form = new FormData(e.currentTarget)
        const changes = {
          title_variants: titles,
          location: String(form.get('location')),
          location_scope: form.get('scope'),
          country_code: form.get('country'),
          remote: form.has('remote'),
          max_days_old: Number(form.get('days')),
          target_postings: Number(form.get('target')),
        }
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
      <h2>Review the search plan</h2>
      <p className="muted">{plan.rationale}</p>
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
              onChange={(e) => edit(e.target.value)}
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
          Area
          <input
            name="location"
            autoComplete="off"
            defaultValue={plan.location}
            maxLength={100}
            required
          />
        </label>
        <label>
          Scope
          <select name="scope" defaultValue={plan.location_scope}>
            {['city', 'region', 'country'].map((x) => (
              <option value={x} key={x}>
                {x}
              </option>
            ))}
          </select>
        </label>
        <label>
          Country
          <select name="country" defaultValue={plan.country_code}>
            <option value="in">India</option>
            <option value="us">US</option>
            <option value="gb">UK</option>
          </select>
        </label>
        <label>
          Days back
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
          Posting target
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
      {recordings &&
        (recordings.nothing_recorded ? (
          <div role="alert" className="caution">
            <strong>This search hasn’t been recorded.</strong>
            <p>Live mode is off. Edit the plan or use a recorded search instead.</p>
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
              Original plan · {recordings.recorded.length} recorded, {recordings.missing.length}{' '}
              unavailable
            </summary>
            {[
              ...recordings.recorded.map((r) => 'Recorded · ' + r),
              ...recordings.missing.map((r) => 'Missing · ' + r),
            ].map((r) => (
              <p key={r}>{r}</p>
            ))}
          </details>
        ))}
      {error && <p role="alert">{error}</p>}
      <div className="actions">
        <button disabled={busy} className="primary">
          Approve and search
        </button>
        <button type="button" disabled={busy} onClick={cancel}>
          Cancel
        </button>
      </div>
    </form>
  )
}
