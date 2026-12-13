import { Activity, Masthead, OverviewCharts } from './Overview'
import { Icon } from './WorkspaceNav'
import { useState } from 'react'
import {
  type Report,
  type PayStrip,
  type SkillChart,
  type Tiers,
  type Count,
  download,
  safeLink,
  fragments,
  candidates,
  plural,
  copy,
  dataLabel,
  emailBody,
  type Fact,
} from './model'
import { Modal } from './shared'

type Proof = {
  label: string
  ids: string[]
  query?: string | null
  options?: Fact[]
}
/** The bottom line's three lines, named for a recruiter scanning the box. */
const BOTTOM: Record<string, string> = {
  'bottom.offer': 'Pay',
  'bottom.difficulty': 'Difficulty',
  'bottom.lead': 'Ad',
}
const tabs = ['Overview', 'Pay & skills', 'Employers', 'Evidence', 'Run details']

export function ReportPanel({
  data,
  sample,
  onRefine,
  onThread,
  title,
  live = false,
  updating = false,
  view,
}: {
  data: Report
  sample: boolean
  onRefine: () => void
  onThread: () => void
  title: string
  /** Fetched live in this session; otherwise the figures come from saved data. */
  live?: boolean
  /** A refinement is running: keep this brief on screen, dimmed, until the new one lands. */
  updating?: boolean
  /** A finished run of this session: the brief sits beside the chat until widened, and back. */
  view?: { wide: boolean; toggle: () => void }
}) {
  const [section, setSection] = useState(() => {
    if (typeof window === 'undefined') return tabs[0]
    const section = new URL(location.href).searchParams.get('section')
    return tabs.find((t) => t === section) ?? tabs[0]
  })
  function select(next: string) {
    const url = new URL(location.href)
    if (next === tabs[0]) url.searchParams.delete('section')
    else url.searchParams.set('section', next)
    history.replaceState(null, '', url)
    setSection(next)
  }
  const [sharing, share] = useState(false)
  const [proof, show] = useState<Proof>()
  const { brief: b, metrics: m, evidence } = data
  const { demand: d, pay, coverage } = m
  const all = d.evidence_ids
  const outlook = b?.hiring_outlook
  const tips = b?.recommendations
  const notes = b?.run_notes
  const date = b?.generated_at ?? d.as_of
  const changed = new Set(data.changes.map((c) => c.text))
  const largest = Math.max(1, ...data.weeks.map((w) => w.ids.length))
  const sources = notes?.source_split
  const reasons = data.reasons ?? {}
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
  const showIds = (label: string, ids: string[]) => show({ label, ids })
  return (
    <article className="report" data-updating={updating || undefined}>
      {/* The status sits outside the busy, inert body so screen readers still announce it. */}
      {updating && (
        <p className="updating" role="status">
          Updating… The previous brief stays here until the new one is ready.
        </p>
      )}
      <div aria-busy={updating} inert={updating}>
        <div className="tools">
          <div className="breadcrumb">
            <a href="/">Dashboard</a>
            <span aria-hidden="true">›</span> Market overview
          </div>
          {b && !updating && (
            <div className="tools-actions">
              {view && (
                <button className="layout-toggle" onClick={view.toggle}>
                  <Icon name={view.wide ? 'chat' : 'dashboard'} />
                  {view.wide ? 'Back to chat' : 'Open dashboard'}
                </button>
              )}
              <button onClick={onRefine}>
                <Icon name="filter" />
                Refine search
              </button>
              <button className="primary" aria-haspopup="dialog" onClick={() => share(true)}>
                <Icon name="export" />
                Export brief
              </button>
            </div>
          )}
        </div>
        <Masthead data={data} title={title} />
        <select
          aria-label="Brief section"
          className="section-select"
          value={section}
          onChange={(e) => select(e.target.value)}
        >
          {tabs.map((tab) => (
            <option key={tab} value={tab}>
              {tab}
              {tab === 'Evidence' ? ' (' + d.relevant_count + ')' : ''}
            </option>
          ))}
        </select>
        <nav className="sections" aria-label="Brief sections">
          {tabs.map((tab) => (
            <button key={tab} aria-pressed={tab === section} onClick={() => select(tab)}>
              {tab}
              {tab === 'Evidence' ? ' (' + d.relevant_count + ')' : ''}
            </button>
          ))}
        </nav>
        <div className="overview" hidden={section !== 'Overview'}>
          <div className="pulse">
            <Activity data={data} show={showIds} />
            <section className="takeaway">
              <h3>Hiring outlook</h3>
              <strong>{outlook?.label ?? (b ? 'Not enough data' : 'Assessing…')}</strong>
              {outlook?.lean && <small>Leaning {outlook.lean}</small>}
              <p>
                {outlook?.implication ||
                  (b
                    ? 'See the research notes for limitations.'
                    : 'Preparing the recommendations…')}
              </p>
              {tips && (
                <a
                  href="#recommendations"
                  onClick={(e) => {
                    e.preventDefault()
                    document.getElementById('recommendations')?.focus()
                  }}
                >
                  Review ad recommendations <span aria-hidden="true">→</span>
                </a>
              )}
            </section>
          </div>
          <OverviewCharts data={data} show={showIds} />
        </div>
        <div className="context" hidden={section !== 'Overview'}>
          <p className="muted scale">
            {data.scale ? (
              prose(data.scale, all, d.market_query)
            ) : (
              <>
                {number(d.relevant_count, 'Job ads read')} job ads read
                {d.market_size != null && d.market_size >= d.relevant_count && (
                  <>
                    {' '}
                    · Adzuna lists {number(d.market_size, 'Adzuna total', [], d.market_query)} live
                    ads for this search
                  </>
                )}
              </>
            )}
          </p>
          <p className="hint">Click any underlined number to see the job ads behind it.</p>
          {b && b.bottom_line.length > 0 && (
            <section className="bottomline print-only" aria-labelledby="bottom-head">
              <h3 className="head" id="bottom-head">
                Bottom line
              </h3>
              <ul>
                {b.bottom_line.map((line) => (
                  <li key={line.key}>
                    <strong>{BOTTOM[line.key] ?? ''}</strong>
                    <span>
                      {prose(line.text, line.evidence_ids.length ? line.evidence_ids : all)}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          )}
          {outlook ? (
            <section className="outlook">
              <div className="flex gap-3 items-center">
                <h3 className="head">What drives this outlook</h3>
                <span className="badge" data-outlook={outlook.label}>
                  {outlook.label ?? 'Not enough data'}
                </span>
                {outlook.lean && <span className="muted">leaning {outlook.lean}</span>}
              </div>
              {outlook.implication && (
                <p className="implication print-only">{outlook.implication}</p>
              )}
              <p>{paragraph(outlook.reason)}</p>
              <small>
                {outlook.confidence} confidence
                {data.plain?.outlook ? ' (' + data.plain.outlook + ')' : ''}. {outlook.caveat}
              </small>
            </section>
          ) : (
            <p className="pending">Writing the hiring outlook…</p>
          )}
          <dl className={m.conversion ? 'tiles' : 'tiles print-only'}>
            {data.tiles.map((t) => (
              <div key={t.label}>
                <dt>{t.label}</dt>
                <dd>
                  {t.evidence_ids.length ? number(t.value, t.label, t.evidence_ids) : t.value}
                </dd>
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
              <small>
                Two searches compared; the job sites can return different ads each time.
              </small>
            </section>
          )}
        </div>
        <section className="charts" hidden={section !== 'Pay & skills' && section !== 'Employers'}>
          <div hidden={section !== 'Pay & skills'}>
            <h3 className="head">{pay.period === 'monthly' ? 'Monthly stipend' : 'Annual pay'}</h3>
            {data.pay_strip ? (
              <>
                <Strip strip={data.pay_strip} show={showIds} />
                <small>
                  {prose(
                    reasons.compensation ?? m.confidence.compensation.reason,
                    pay.evidence_ids,
                  )}
                </small>
              </>
            ) : (
              <p className="muted">Too few ads state pay to give a pay range.</p>
            )}
            <p>
              {number(data.disclosure, 'Ads that state pay', pay.disclosed_ids)} of ads state pay
            </p>
          </div>
          <div hidden={section !== 'Employers'}>
            <h3 className="head">Posting age</h3>
            {!data.weeks.length && <p>No dates available.</p>}
            <div className="bins">
              {data.weeks.map((w) => (
                <button
                  key={w.label}
                  onClick={() => showIds(w.label, w.ids)}
                  aria-haspopup="dialog"
                  aria-label={w.label + ' · ' + plural(w.ids.length, 'ad')}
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
            <small>Days before the newest ad we read.</small>
          </div>
          <div hidden={section !== 'Pay & skills'}>
            <h3 className="head">Skills in demand</h3>
            {data.skill_chart ? (
              <>
                <small>
                  {prose(reasons.skills ?? m.confidence.skills.reason, m.skills.with_skills_ids)}
                </small>
                <Skills chart={data.skill_chart} show={showIds} />
              </>
            ) : (
              <p>{paragraph(coverage.skills.gap_note ?? 'Too few mentions.')}</p>
            )}
          </div>
          <div hidden={section !== 'Employers'}>
            <h3 className="head">Top employers</h3>
            {data.employer_chart.note && <p>{data.employer_chart.note}</p>}
            {data.employer_chart.bars.map((item) => (
              <button
                className="bar employer"
                key={item.label}
                aria-haspopup="dialog"
                onClick={() => showIds(item.label, item.evidence_ids)}
              >
                <span>{item.label}</span>
                <span className="dots" aria-hidden="true">
                  {'●'.repeat(Math.min(item.count, 8))}
                </span>
                <u>{item.count}</u>
              </button>
            ))}
            <small>Each ad is counted once.</small>
          </div>
          <div hidden={section !== 'Employers'} className="wide">
            <h3 className="head">Where competitors advertise</h3>
            {data.channel_chart ? (
              <>
                <p>{prose(data.channel_chart.headline, data.channel_chart.evidence_ids)}</p>
                {data.channel_chart.bars.map((item) => (
                  <Bar key={item.label} item={item} show={showIds} />
                ))}
              </>
            ) : (
              <p className="muted">
                {coverage.channels?.gap_note
                  ? 'Not enough data: ' +
                    coverage.channels.gap_note.replace(/^where competitors advertise: /, '') +
                    '.'
                  : 'Not available for this saved brief.'}
              </p>
            )}
          </div>
        </section>
        {tips && (
          <section
            id="recommendations"
            tabIndex={-1}
            hidden={section !== 'Overview'}
            className="tips"
          >
            <h3 className="head">For your job ad</h3>
            <p>
              Use <strong>{tips.suggested_title}</strong>
              {tips.title_note && ' · ' + tips.title_note}
            </p>
            {tips.skill_tiers && <TierList tiers={tips.skill_tiers} />}
            {tips.ad_tips.length > 0 && (
              <ul>
                {tips.ad_tips.map((t) => (
                  <li key={t.text}>{prose(t.text, t.evidence_ids)}</li>
                ))}
              </ul>
            )}
          </section>
        )}

        {section === 'Evidence' && (
          <section className="ad-directory">
            <h3 className="head">Analysed job ads</h3>
            {all.map((id) => (
              <CitationRow key={id} id={id} data={data} />
            ))}
          </section>
        )}
        <section className="run-panel" hidden={section !== 'Run details'}>
          <h3 className="head">Research thread</h3>
          <p>{dataLabel(data.synthetic, live && !sample, date)}</p>
          <button className="open-trace" disabled={!b} onClick={onThread}>
            View conversation and trace
          </button>
          {data.plain && data.plain.notes.length > 0 && (
            <section className="caveats" aria-labelledby="caveats-head">
              <h3 className="head" id="caveats-head">
                Things to know
              </h3>
              <ul>
                {data.plain.notes.map((s, i) => (
                  <li key={i}>{prose(s)}</li>
                ))}
              </ul>
            </section>
          )}
          {b && (
            <details>
              <summary>Findings and confidence</summary>
              {b.insights.map((i, index) =>
                changed.has(i.statement) ? null : (
                  <div className="finding" key={i.statement}>
                    <strong>
                      {i.dimension} · {i.confidence}
                    </strong>
                    <p>{prose(i.statement, i.evidence_ids, i.query)}</p>
                    <small>
                      {prose(data.plain?.insights[index] ?? i.confidence_reason, i.evidence_ids)}
                    </small>
                  </div>
                ),
              )}
            </details>
          )}
          {notes && (
            <details className="made">
              <summary>How this brief was made</summary>
              <ul>
                {sources && (
                  <li>
                    Ads by source:{' '}
                    {Object.entries(sources).map(([label, n], i) => (
                      <span key={label}>
                        {i > 0 && ', '}
                        {number(
                          n,
                          label,
                          Object.keys(evidence).filter(
                            (k) => evidence[k].source === label.toLowerCase(),
                          ),
                        )}{' '}
                        <span translate="no">{label}</span>
                      </span>
                    ))}
                    .
                  </li>
                )}
                {[...notes.searches, ...notes.assumptions].map((s, i) => (
                  <li key={i}>{prose(s)}</li>
                ))}
              </ul>
            </details>
          )}
        </section>
        <footer>
          {Object.values(evidence).some((p) => p.source === 'adzuna') && (
            <>
              <a href="https://www.adzuna.com" target="_blank" rel="noreferrer">
                Jobs by <span translate="no">Adzuna</span> <span aria-hidden="true">↗</span>
              </a>
              <span className="print-only">
                {' '}
                · Talent Market Scout · {dataLabel(data.synthetic, live && !sample, date)}
              </span>
            </>
          )}
          <span>{dataLabel(data.synthetic, live && !sample, date)}</span>
        </footer>
      </div>
      {sharing && b && (
        <Modal title="Export brief" close={() => share(false)}>
          <Sharing data={data} />
        </Modal>
      )}
      {proof && (
        <Modal title="The job ads behind this figure" close={() => show(undefined)}>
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
          {proof.query && <p>Total reported by {proof.query}</p>}
          <small>{plural(proof.ids.length, 'job ad')} behind this figure</small>
          {proof.ids.map((id) => (
            <CitationRow id={id} key={id} data={data} />
          ))}
        </Modal>
      )}
    </article>
  )
}

function CitationRow({ id, data }: { id: string; data: Report }) {
  const { evidence } = data
  const p = evidence[id]
  if (!p) return <p>{id}</p>
  const href = safeLink(p.url)
  return (
    <div className="citation">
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
}

/** Copy for email, the job-ad starter, print to PDF; and download the original files. */
function Sharing({ data }: { data: Report }) {
  const [status, say] = useState('')
  async function put(text: string, what: string) {
    try {
      await copy(text)
      say(what + ' copied. Paste it where you need it.')
    } catch {
      say('Copying was blocked by the browser. Download the brief instead.')
    }
  }
  const b = data.brief!
  return (
    <div className="sharing">
      {data.email && (
        <button onClick={() => put(emailBody(data.email!, location.href), 'Email summary')}>
          Copy for email
        </button>
      )}
      {data.ad_starter && (
        <button onClick={() => put(data.ad_starter!, 'Job ad starter')}>Copy job ad starter</button>
      )}
      <button onClick={() => window.print()}>Download PDF</button>

      <button onClick={() => download('brief.md', data.markdown ?? '')}>
        Markdown (<span translate="no">brief.md</span>) <span aria-hidden="true">↓</span>
      </button>
      <button onClick={() => download('brief.json', JSON.stringify(b, null, 2))}>
        JSON (<span translate="no">brief.json</span>) <span aria-hidden="true">↓</span>
      </button>
      {/* Always mounted: a live region added together with its text is often not announced. */}
      <p role="status" className={status ? 'copied' : 'sr-only'}>
        {status}
      </p>
    </div>
  )
}

function TierList({ tiers }: { tiers: Tiers }) {
  const rows: [string, Count[]][] = [
    ['Must-have', tiers.must_have],
    ['Common', tiers.common],
    ['Differentiators', tiers.differentiators],
  ]
  return (
    <dl className="tierlist">
      {rows
        .filter(([, items]) => items.length)
        .map(([name, items]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>
              {items.map((i) => i.label + ' (' + Math.round(i.share * 100) + '%)').join(', ')}
            </dd>
          </div>
        ))}
      <small>Share of the {plural(tiers.base, 'ad')} that list skills.</small>
    </dl>
  )
}

type Show = (label: string, ids: string[]) => void

function Bar({ item, show }: { item: Count; show: Show }) {
  return (
    <button
      className="bar"
      aria-haspopup="dialog"
      aria-label={item.label + ': ' + plural(item.count, 'ad') + ' · show evidence'}
      onClick={() => show(item.label, item.evidence_ids)}
    >
      <span>{item.label}</span>
      <span className="track" aria-hidden="true">
        <i style={{ width: item.share * 100 + '%' }} />
      </span>
      <u>{item.count}</u>
    </button>
  )
}

/** Min and max at the ends, the typical range (middle half of salaries) shaded, the median
 * marked. Positions come from Python; the description repeats every figure for screen readers. */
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
        Typical pay range (middle half of salaries):{' '}
        <button
          className="figure"
          aria-haspopup="dialog"
          onClick={() => show('Typical ' + noun + ' range', strip.marks[1].evidence_ids)}
        >
          {strip.marks[1].value} to {strip.marks[3].value}
        </button>
      </p>
    </figure>
  )
}

const TIER_NOTES = {
  'Must-have': 'in half or more of the ads',
  Common: 'in a fifth to half of the ads',
  Differentiator: 'in under a fifth of the ads',
} as const

function Skills({ chart, show }: { chart: SkillChart; show: Show }) {
  const bar = (item: SkillChart['bars'][number]) => <Bar key={item.label} item={item} show={show} />
  return (
    <>
      <p className="muted">Ads asking for each skill, {chart.base}.</p>
      {(Object.keys(TIER_NOTES) as (keyof typeof TIER_NOTES)[]).map((tier) => {
        const bars = chart.bars.filter((b) => (b.tier ?? 'Differentiator') === tier)
        if (!bars.length) return null
        return (
          <div className="tier" key={tier}>
            <h4>
              {tier === 'Differentiator' ? 'Differentiators' : tier}{' '}
              <small>{TIER_NOTES[tier]}</small>
            </h4>
            {bars.map(bar)}
          </div>
        )
      })}
      {chart.more.length > 0 && (
        <details className="more">
          <summary>+{chart.more.length} more</summary>
          {chart.more.map(bar)}
        </details>
      )}
    </>
  )
}
