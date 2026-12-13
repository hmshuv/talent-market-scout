import { useState } from 'react'
import {
  type Report,
  type PayStrip,
  type SkillChart,
  download,
  safeLink,
  fragments,
  candidates,
  plural,
  type Fact,
} from './model'
import { Modal } from './shared'

type Proof = {
  label: string
  ids: string[]
  query?: string | null
  options?: Fact[]
}
const dateFormat = new Intl.DateTimeFormat(undefined, {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
  timeZone: 'UTC',
})
export function ReportPanel({
  data,
  sample,
  title,
  updating = false,
}: {
  data: Report
  sample: boolean
  title: string
  /** A refinement is running: keep this brief on screen, dimmed, until the new one lands. */
  updating?: boolean
}) {
  const [proof, show] = useState<Proof>()
  const { brief: b, metrics: m, evidence } = data
  const { demand: d, pay, coverage } = m
  const all = d.evidence_ids
  const outlook = b?.hiring_outlook
  const tips = b?.recommendations
  const notes = b?.run_notes
  const date = d.as_of ?? b?.generated_at
  const changed = new Set(data.changes.map((c) => c.text))
  const largest = Math.max(1, ...data.weeks.map((w) => w.ids.length))
  const sources = notes?.source_split
  const number = (
    value: React.ReactNode,
    label: string,
    ids = all,
    query?: string | null,
    options?: Fact[],
  ) => (
    <button
      className="figure"
      aria-haspopup="dialog"
      // A whole sentence as a button name is noise; long labels stay in the dialog's title.
      aria-label={String(value) + (label.length > 60 ? '' : ' · ' + label) + ' · show evidence'}
      onClick={() => show({ label, ids, query, options })}
    >
      {value}
    </button>
  )
  function prose(text: string, ids = all, query?: string | null) {
    return fragments(text).map((s, i) =>
      i % 2 ? <span key={i}>{number(s, s + ' · ' + text, ids, query)}</span> : s,
    )
  }
  function paragraph(text: string) {
    return text.split(/(?<=[.!?])\s+/).map((sentence, i) => (
      <span key={i}>
        {fragments(sentence).map((val, k) => {
          if (!(k % 2)) return val
          const options = candidates(data.facts, val, sentence)
          const primary = options.length === 1 ? options[0] : undefined
          const ids = val === String(all.length) ? all : (primary?.evidence_ids ?? all)
          return (
            <span key={k}>
              {number(val, primary?.text ?? sentence, ids, primary?.query, options)}
            </span>
          )
        })}{' '}
      </span>
    ))
  }
  return (
    <article className="report" data-updating={updating || undefined}>
      {/* The status sits outside the busy, inert body so screen readers still announce it. */}
      {updating && (
        <p className="updating" role="status">
          Updating… The previous brief stays here until the new one is ready.
        </p>
      )}
      <div aria-busy={updating} inert={updating}>
        <div className="flex justify-between gap-3 flex-wrap items-center reportbar">
          <span>
            {data.synthetic ? 'Synthetic example' : sample ? 'Saved analysis' : 'Market brief'}
            {date && ' · data through ' + dateFormat.format(new Date(date))}
          </span>
          {b && (
            <div className="flex gap-4">
              <button onClick={() => download('brief.md', data.markdown ?? '')}>
                Download <span translate="no">brief.md</span> <span aria-hidden="true">↓</span>
              </button>
              <button onClick={() => download('brief.json', JSON.stringify(b, null, 2))}>
                Download <span translate="no">brief.json</span> <span aria-hidden="true">↓</span>
              </button>
            </div>
          )}
        </div>
        <h2 className="headline">{b ? b.role + ', ' + b.location : title}</h2>
        <div className="muted">
          {sources &&
            Object.entries(sources).map(([label, n]) => (
              <span key={label}>
                {number(
                  n,
                  label,
                  Object.keys(evidence).filter((k) => evidence[k].source === label.toLowerCase()),
                )}{' '}
                <span translate="no">{label}</span> ·{' '}
              </span>
            ))}
          {number(d.relevant_count, 'Analysed postings')} analysed{' '}
          {d.market_size != null && (
            <>· {number(d.market_size, 'Adzuna query', [], d.market_query)} listed on Adzuna</>
          )}
        </div>
        {sample && (
          <p className="preview-note">
            Saved pipeline run. Expand the timeline to inspect model calls and evidence.
          </p>
        )}
        {outlook ? (
          <section className="outlook">
            <div className="flex gap-3 items-center">
              <h3 className="head">Hiring outlook</h3>
              <span className="badge" data-outlook={outlook.label}>
                {outlook.label ?? 'Insufficient data'}
              </span>
              {outlook.lean && <span className="muted">leaning {outlook.lean}</span>}
            </div>
            <p>{paragraph(outlook.reason)}</p>
            <small>
              {outlook.confidence} confidence. {outlook.caveat}
            </small>
          </section>
        ) : (
          <p className="pending">Writing the hiring outlook…</p>
        )}
        <dl className="tiles">
          {data.tiles.map((t) => (
            <div key={t.label}>
              <dt>{t.label}</dt>
              <dd>{t.evidence_ids.length ? number(t.value, t.label, t.evidence_ids) : t.value}</dd>
              {t.confidence && (
                <span className="confidence" data-level={t.confidence}>
                  {t.confidence} confidence
                </span>
              )}
              <small>{t.caption}</small>
            </div>
          ))}
        </dl>
        {b && <p className="lede">{paragraph(b.summary)}</p>}
        {data.changes.length > 0 && (
          <section className="changes" aria-labelledby="changes-head">
            <h3 className="head" id="changes-head">
              What changed since the previous brief
            </h3>
            {data.changes.map((c) => (
              <p className="trend" key={c.text}>
                {prose(c.text, c.evidence_ids)}
              </p>
            ))}
            <small>Two search samples compared; coverage can differ between runs.</small>
          </section>
        )}
        <section className="charts">
          <div>
            <h3 className="head">{pay.period === 'monthly' ? 'Monthly stipend' : 'Annual pay'}</h3>
            {data.pay_strip ? (
              <>
                <Strip strip={data.pay_strip} show={(label, ids) => show({ label, ids })} />
                <small>{prose(m.confidence.compensation.reason, pay.evidence_ids)}</small>
              </>
            ) : (
              <p className="muted">Too few disclosed salaries for a reliable pay band.</p>
            )}
            <p>{number(data.disclosure, 'Salary disclosed', pay.disclosed_ids)} disclose pay</p>
          </div>
          <div>
            <h3 className="head">Posting age</h3>
            {!data.weeks.length && <p>No dates available.</p>}
            <div className="bins">
              {data.weeks.map((w) => (
                <button
                  key={w.label}
                  onClick={() => show({ label: w.label, ids: w.ids })}
                  aria-haspopup="dialog"
                  aria-label={w.label + ' · ' + plural(w.ids.length, 'posting')}
                >
                  <span>{w.ids.length}</span>
                  <i
                    style={{
                      height: Math.max(1, (w.ids.length / largest) * 72),
                    }}
                  />
                  <small>{w.label.replace(' days', 'd')}</small>
                </button>
              ))}
            </div>
            <small>Days before the newest posting in this sample.</small>
          </div>
          <div>
            <h3 className="head">Skills in demand</h3>
            {data.skill_chart ? (
              <>
                <small>{prose(m.confidence.skills.reason, m.skills.with_skills_ids)}</small>
                <Skills chart={data.skill_chart} show={(label, ids) => show({ label, ids })} />
              </>
            ) : (
              <p>{paragraph(coverage.skills.gap_note ?? 'Too few mentions.')}</p>
            )}
          </div>
          <div>
            <h3 className="head">Top employers</h3>
            {data.employer_chart.note && <p>{data.employer_chart.note}</p>}
            {data.employer_chart.bars.map((item) => (
              <button
                className="bar employer"
                key={item.label}
                aria-haspopup="dialog"
                onClick={() => show({ label: item.label, ids: item.evidence_ids })}
              >
                <span>{item.label}</span>
                <span className="dots" aria-hidden="true">
                  {'●'.repeat(Math.min(item.count, 8))}
                </span>
                <u>{item.count}</u>
              </button>
            ))}
            <small>Counts reflect distinct postings in this sample.</small>
          </div>
        </section>
        {tips && (
          <section className="tips">
            <h3 className="head">For your job ad</h3>
            <p>
              Use <strong>{tips.suggested_title}</strong>
              {tips.title_note && ' · ' + tips.title_note}
            </p>
            {tips.lead_skills.length > 0 && <p>Lead with {tips.lead_skills.join(', ')}.</p>}
            {tips.ad_tips.length > 0 && (
              <ul>
                {tips.ad_tips.map((t) => (
                  <li key={t.text}>{prose(t.text, t.evidence_ids)}</li>
                ))}
              </ul>
            )}
          </section>
        )}
        {b && (
          <details>
            <summary>Findings and confidence</summary>
            {b.insights
              .filter((i) => !changed.has(i.statement))
              .map((i) => (
                <div className="finding" key={i.statement}>
                  <strong>
                    {i.dimension} · {i.confidence}
                  </strong>
                  <p>{prose(i.statement, i.evidence_ids, i.query)}</p>
                  <small>{prose(i.confidence_reason, i.evidence_ids)}</small>
                </div>
              ))}
          </details>
        )}
        {notes && (
          <details>
            <summary>Run notes and assumptions</summary>
            <ul>
              {[...notes.warnings, ...notes.data_gaps, ...notes.searches, ...notes.assumptions].map(
                (s, i) => (
                  <li key={i}>{prose(s)}</li>
                ),
              )}
            </ul>
          </details>
        )}
        {Object.values(evidence).some((p) => p.source === 'adzuna') && (
          <footer>
            <a href="https://www.adzuna.com" target="_blank" rel="noreferrer">
              Jobs by <span translate="no">Adzuna</span> <span aria-hidden="true">↗</span>
            </a>
          </footer>
        )}
      </div>
      {proof && (
        <Modal title="Posting evidence" close={() => show(undefined)}>
          <p>{proof.label}</p>
          {proof.options && proof.options.length > 1 && (
            <section>
              <h3>Facts with this value</h3>
              {proof.options.map((f) => (
                <button
                  key={f.text}
                  className="recording"
                  onClick={() => show({ label: f.text, ids: f.evidence_ids, query: f.query })}
                >
                  {f.text}
                </button>
              ))}
            </section>
          )}
          {proof.query && <p>API count · {proof.query}</p>}
          <small>{plural(proof.ids.length, 'posting')} in this evidence set</small>
          {proof.ids.map((id) => {
            const p = evidence[id]
            if (!p) return <p key={id}>{id}</p>
            const href = safeLink(p.url)
            return (
              <div className="citation" key={id}>
                {href ? (
                  <a href={href} target="_blank" rel="noreferrer">
                    {p.title} <span aria-hidden="true">↗</span>
                  </a>
                ) : (
                  p.title
                )}
                <small>
                  {p.company ?? 'Employer withheld'} · {p.source} · {id}
                </small>
              </div>
            )
          })}
        </Modal>
      )}
    </article>
  )
}

type Show = (label: string, ids: string[]) => void

/** Min and max at the ends, the middle 50% shaded, the median marked. Positions come from
 * Python; the description repeats every figure for screen readers. */
function Strip({ strip, show }: { strip: PayStrip; show: Show }) {
  const [low, , median, , high] = strip.marks
  const [left, right] = strip.band
  const noun = strip.title.toLowerCase()
  return (
    <figure className="paystrip">
      <div className="marker">
        <button
          className="figure"
          style={{ '--at': median.at + '%' } as React.CSSProperties}
          aria-haspopup="dialog"
          aria-label={'Median ' + median.value + ' · show evidence'}
          onClick={() => show('Median ' + noun, median.evidence_ids)}
        >
          <small>Median</small>
          {median.value}
        </button>
      </div>
      <div className="strip" role="img" aria-label={strip.description}>
        <span className="band" style={{ left: left + '%', width: right - left + '%' }} />
        <span className="median" style={{ left: median.at + '%' }} />
      </div>
      <div className="ends">
        {[low, high].map((mark) => (
          <button
            key={mark.label}
            className="figure"
            aria-haspopup="dialog"
            aria-label={mark.label + ' ' + mark.value + ' · show evidence'}
            onClick={() => show(mark.label + ' ' + noun, mark.evidence_ids)}
          >
            <small>{mark.label}</small>
            {mark.value}
          </button>
        ))}
      </div>
      <p className="band-note">
        Middle 50%:{' '}
        <button
          className="figure"
          aria-haspopup="dialog"
          onClick={() => show('Middle 50% of ' + noun, strip.marks[1].evidence_ids)}
        >
          {strip.marks[1].value} to {strip.marks[3].value}
        </button>
      </p>
    </figure>
  )
}

function Skills({ chart, show }: { chart: SkillChart; show: Show }) {
  const bar = (item: SkillChart['bars'][number]) => (
    <button
      className="bar"
      key={item.label}
      aria-haspopup="dialog"
      aria-label={item.label + ': ' + plural(item.count, 'posting') + ' · show evidence'}
      onClick={() => show(item.label, item.evidence_ids)}
    >
      <span>{item.label}</span>
      <span className="track" aria-hidden="true">
        <i style={{ width: item.share * 100 + '%' }} />
      </span>
      <u>{item.count}</u>
    </button>
  )
  return (
    <>
      <p className="muted">Postings asking for each skill, {chart.base}.</p>
      {chart.bars.map(bar)}
      {chart.more.length > 0 && (
        <details className="more">
          <summary>+{chart.more.length} more</summary>
          {chart.more.map(bar)}
        </details>
      )}
    </>
  )
}
