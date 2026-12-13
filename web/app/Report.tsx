import { useState } from 'react'
import { type Report, download, safeLink, fragments, candidates, type Fact } from './model'
import { Modal } from './shared'

type Proof = { label: string; ids: string[]; query?: string | null; options?: Fact[] }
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
}: {
  data: Report
  sample: boolean
  title: string
}) {
  const [proof, show] = useState<Proof>()
  const { brief: b, metrics: m, evidence } = data
  const { demand: d, pay, skills, coverage } = m
  const all = d.evidence_ids
  const recent = d.posted_within[1]
  const outlook = b?.hiring_outlook
  const tips = b?.recommendations
  const notes = b?.run_notes
  const date = d.as_of ?? b?.generated_at
  const paid = coverage.pay.eligible && data.salary.length === 3
  const grouped = new Map<string, typeof skills.top_skills>()
  for (const item of skills.top_skills) {
    const category = data.categories[item.label]
    if (!grouped.has(category)) grouped.set(category, [])
    grouped.get(category)!.push(item)
  }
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
      aria-label={String(value) + ' · ' + label + ' · show evidence'}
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
  const medianPosition =
    pay.p75 === pay.p25 ? 50 : (100 * (pay.median! - pay.p25!)) / (pay.p75! - pay.p25!)
  return (
    <article className="report">
      <div className="flex justify-between gap-3 flex-wrap items-center reportbar">
        <span>
          {data.synthetic ? 'Synthetic example' : sample ? 'Recorded preview' : 'Market brief'}
          {date && ' · data through ' + dateFormat.format(new Date(date))}
        </span>
        {b && (
          <div className="flex gap-4">
            <button onClick={() => download('brief.md', data.markdown ?? '')}>brief.md ↓</button>
            <button onClick={() => download('brief.json', JSON.stringify(b, null, 2))}>
              brief.json ↓
            </button>
          </div>
        )}
      </div>
      <h1>{b ? b.role + ', ' + b.location : title}</h1>
      <div className="muted">
        {sources &&
          Object.entries(sources).map(([label, n]) => (
            <span key={label}>
              {number(
                n,
                label,
                Object.keys(evidence).filter((k) => evidence[k].source === label.toLowerCase()),
              )}{' '}
              {label} ·{' '}
            </span>
          ))}
        {number(d.relevant_count, 'Analysed postings')} analysed{' '}
        {d.market_size != null && (
          <>· {number(d.market_size, 'Adzuna query', [], d.market_query)} listed on Adzuna</>
        )}
      </div>
      {sample && (
        <p className="preview-note">
          Title matches, dictionary skills and structured salaries only. No model calls.
        </p>
      )}
      {outlook ? (
        <section className="outlook">
          <div className="flex gap-3 items-center">
            <h2>Hiring outlook</h2>
            <span className="badge" data-outlook={outlook.label}>
              {outlook.label ?? 'Insufficient data'}
            </span>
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
        <div>
          <dt>Relevant postings</dt>
          <dd>{number(d.relevant_count, 'Relevant postings')}</dd>
          <small>After review</small>
        </div>
        <div>
          <dt>Recent postings</dt>
          <dd>
            {recent && d.dated_count
              ? number(data.fresh, 'Posted in the last 14 days', recent.evidence_ids)
              : '—'}
          </dd>
          <small>Last {number(14, 'Posted in the last 14 days', recent?.evidence_ids)} days</small>
        </div>
        <div>
          <dt>Median annual pay</dt>
          <dd>{paid ? number(data.salary[1], 'Annual pay', pay.evidence_ids) : '—'}</dd>
          <small>
            {paid ? (
              <>From {number(pay.sample_size, 'Pay sample', pay.evidence_ids)} salaries</>
            ) : (
              'Too few salaries'
            )}
          </small>
        </div>
        <div>
          <dt>Employers</dt>
          <dd>
            {number(
              d.unique_employers,
              'Unique employers',
              all.filter((k) => evidence[k]?.company),
            )}
          </dd>
          <small>Distinct names</small>
        </div>
      </dl>
      {b && <p className="lede">{paragraph(b.summary)}</p>}
      {m.conversion && (
        <p>
          {prose(
            m.conversion.mentions.count +
              ' of ' +
              m.conversion.analysed_count +
              ' postings mention a PPO or full-time conversion.',
            m.conversion.mentions.evidence_ids,
          )}
        </p>
      )}
      {b?.insights.some((i) => i.statement.includes('since ')) && (
        <h2 className="mt-5">What changed since the previous brief</h2>
      )}
      {b?.insights
        .filter((i) => i.statement.includes('since '))
        .map((i) => (
          <p className="trend" key={i.statement}>
            {prose(i.statement, i.evidence_ids)}
          </p>
        ))}
      <section className="charts">
        <div>
          <h2>Annual pay</h2>
          {paid ? (
            <>
              <div className="strip">
                <i style={{ left: medianPosition + '%' }} />
              </div>
              <div className="flex justify-between gap-2">
                {data.salary.map((value, i) => (
                  <div key={i}>
                    <small>{['Lower quartile', 'Median', 'Upper quartile'][i]}</small>
                    {number(value, 'Annual pay', pay.evidence_ids)}
                  </div>
                ))}
              </div>
              <small>{prose(m.confidence.compensation.reason, pay.evidence_ids)}</small>
            </>
          ) : (
            <p className="muted">Too few disclosed salaries for a reliable pay band.</p>
          )}
          <p>{number(data.disclosure, 'Salary disclosed', pay.disclosed_ids)} disclose pay</p>
        </div>
        <div>
          <h2>Posting age</h2>
          {!data.weeks.length && <p>No dates available.</p>}
          <div className="bins">
            {data.weeks.map((w) => (
              <button
                key={w.label}
                onClick={() => show({ label: w.label, ids: w.ids })}
                aria-haspopup="dialog"
                aria-label={w.label + ' · ' + w.ids.length + ' postings'}
              >
                <span>{w.ids.length}</span>
                <i style={{ height: Math.max(1, (w.ids.length / largest) * 72) }} />
                <small>{w.label.replace(' days', 'd')}</small>
              </button>
            ))}
          </div>
          <small>Days before the newest posting in this sample.</small>
        </div>
        <div>
          <h2>Skills in demand</h2>
          {coverage.skills.eligible ? (
            <>
              <small>{prose(m.confidence.skills.reason, skills.with_skills_ids)}</small>
              {[...grouped].map(([category, items]) => (
                <div key={category}>
                  <h3>{category}</h3>
                  {items.map((item) => (
                    <button
                      className="bar"
                      key={item.label}
                      aria-haspopup="dialog"
                      onClick={() => show({ label: item.label, ids: item.evidence_ids })}
                    >
                      <span>{item.label}</span>
                      <span className="track">
                        <i style={{ width: item.share * 100 + '%' }} />
                      </span>
                      <u>{item.count}</u>
                    </button>
                  ))}
                </div>
              ))}
            </>
          ) : (
            <p>{paragraph(coverage.skills.gap_note ?? 'Too few mentions.')}</p>
          )}
        </div>
        <div>
          <h2>Top employers</h2>
          {!d.top_employers.length && <p>No named employers.</p>}
          {d.top_employers.map((item) => (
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
          <h2>For your job ad</h2>
          <p>
            Use <strong>{tips.suggested_title}</strong>
            {tips.title_note && ' · ' + tips.title_note}
          </p>
          {tips.lead_skills.length > 0 && <p>Lead with {tips.lead_skills.join(', ')}.</p>}
          <ul>
            {tips.ad_tips.map((t) => (
              <li key={t.text}>{prose(t.text, t.evidence_ids)}</li>
            ))}
          </ul>
        </section>
      )}
      {b && (
        <details>
          <summary>Findings and confidence</summary>
          {b.insights
            .filter((i) => !i.statement.includes('since '))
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
            Jobs by Adzuna ↗
          </a>
        </footer>
      )}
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
          <small>{proof.ids.length} postings in this evidence set</small>
          {proof.ids.map((id) => {
            const p = evidence[id]
            if (!p) return <p key={id}>{id}</p>
            const href = safeLink(p.url)
            return (
              <div className="citation" key={id}>
                {href ? (
                  <a href={href} target="_blank" rel="noreferrer">
                    {p.title} ↗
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
