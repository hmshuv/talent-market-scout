import type { Report } from './model'
import { countryName, marketArt, plural } from './model'

type Show = (label: string, ids: string[]) => void
export function Masthead({ data, title }: { data: Report; title: string }) {
  const b = data.brief
  if (!b) return <h2 className="headline">{title}</h2>
  const art = marketArt(b.location)
  const date = new Intl.DateTimeFormat('en-GB', { dateStyle: 'long' }).format(
    new Date(b.generated_at),
  )
  return (
    <div className="masthead">
      <div>
        <div className="place">
          <strong>{b.location}</strong>
          {data.country && <span>{countryName(data.country).replace(/^the /, '')}</span>}
        </div>
        <h2 className="headline">{b.role}</h2>
        <p>
          {data.synthetic ? 'Synthetic example' : 'Market brief'} for{' '}
          <time dateTime={b.generated_at}>{date}</time>
        </p>
      </div>
      <div aria-hidden="true" className="illustration">
        {['', '#dark'].map((theme) => (
          <img key={theme} width="556" height="218" src={'/' + art + '.svg' + theme} alt="" />
        ))}
      </div>
    </div>
  )
}

export function Activity({ data, show }: { data: Report; show: Show }) {
  const d = data.metrics.demand
  const groups = data.activity ?? data.weeks
  const recent = d.posted_within[1]
  const partial = d.dated_count !== d.relevant_count
  return (
    <section className="activity">
      <div className="activity-head">
        <h3 className="head">Hiring activity</h3>
        <button onClick={() => show('Analysed ads', d.evidence_ids)}>
          {plural(d.relevant_count, 'ad')} across {plural(d.unique_employers, 'employer')}
        </button>
      </div>
      {recent && d.dated_count > 0 && data.fresh ? (
        <div className="fresh">
          <button
            aria-haspopup="dialog"
            onClick={() => show('Ads posted in the last 14 days', recent.evidence_ids)}
          >
            {data.fresh}
          </button>
          <span>
            of {partial ? 'dated ' : ''}ads were posted
            <br />
            in the last 14 days
          </span>
          <small>Each square is one ad</small>
        </div>
      ) : (
        <p>Too few posting dates to show hiring pace.</p>
      )}
      <div
        className="waffle"
        aria-hidden="true"
        style={{ '--rows': Math.max(1, Math.ceil(d.relevant_count / 24)) } as React.CSSProperties}
      >
        {groups.map((g, i) => g.ids.map((id) => <i key={id} data-color={i} />))}
      </div>
      <div className="legend">
        {groups.map(
          (g, i) =>
            g.ids.length > 0 && (
              <button key={g.label} aria-haspopup="dialog" onClick={() => show(g.label, g.ids)}>
                <i data-color={i} />
                {g.label} <b>{g.ids.length}</b>
              </button>
            ),
        )}
      </div>
    </section>
  )
}

export function OverviewCharts({ data, show }: { data: Report; show: Show }) {
  const { skills, pay, confidence, coverage } = data.metrics
  const strip = data.pay_strip
  const median = strip?.marks[2]
  return (
    <div className="snapshot">
      <section>
        <h3 className="head">Most requested skills</h3>
        {data.skill_chart ? (
          <>
            <small>
              Share of the {skills.with_skills_count} {skills.basis === 'full_text' ? 'full ' : ''}
              ads that name a skill
            </small>
            {data.skill_chart.bars.slice(0, 5).map((item) => (
              <button
                className="skill-row"
                key={item.label}
                aria-haspopup="dialog"
                onClick={() => show(item.label, item.evidence_ids)}
              >
                <span>{item.label}</span>
                <span className="track">
                  <i style={{ width: item.share * 100 + '%' }} />
                </span>
                <b>{Math.round(item.share * 100)}%</b>
              </button>
            ))}
            {confidence.skills.level === 'Low' && (
              <small>Low confidence. {data.reasons.skills}</small>
            )}
          </>
        ) : (
          <p>{coverage.skills.gap_note || 'Too few ads name skills.'}</p>
        )}
      </section>
      <section>
        <h3 className="head">{pay.period === 'monthly' ? 'Monthly stipend' : 'Annual pay'}</h3>
        {strip && median ? (
          <>
            <small>
              {plural(pay.sample_size, 'ad')} with usable pay.{' '}
              {confidence.compensation.level === 'Low'
                ? 'Treat this as a rough guide.'
                : confidence.compensation.level + ' confidence.'}
            </small>
            <button className="pay-number" onClick={() => show('Median pay', median.evidence_ids)}>
              {median.value} <span>median</span>
            </button>
            <div className="strip" role="img" aria-label={strip.description}>
              <span
                className="band"
                style={{ left: strip.band[0] + '%', width: strip.band[1] - strip.band[0] + '%' }}
              />
              <span className="median" style={{ left: median.at + '%' }} />
            </div>
            <div className="pay-marks">
              {/* The middle three marks, labelled by the server in plain words: the brief's
                  plain-language rule bans statistics jargon in client text. */}
              {strip.marks.slice(1, 4).map((mark) => (
                <button key={mark.label} onClick={() => show(mark.label, mark.evidence_ids)}>
                  {mark.value}
                  <small>{mark.label}</small>
                </button>
              ))}
            </div>
          </>
        ) : (
          <>
            <p>Too few ads state pay to give a reliable range.</p>
            <button
              className="disclosure"
              onClick={() => show('Ads stating pay', pay.disclosed_ids)}
            >
              {data.disclosure} disclose pay
            </button>
          </>
        )}
      </section>
    </div>
  )
}
