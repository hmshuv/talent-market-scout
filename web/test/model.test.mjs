import test from 'node:test'
import assert from 'node:assert/strict'
import {
  api,
  candidates,
  fragments,
  stages,
  thread,
  safeLink,
  preferenceLabel,
  reportTitle,
  planFields,
  plural,
  sampleLine,
  stepName,
  emailBody,
  dataLabel,
  planSummary,
  pauseLine,
  traceRows,
  pauseAnswers,
  agentState,
  liveNarration,
  dashboard,
} from '../app/model.ts'
import { readFileSync } from 'node:fs'

test('stopped runs distinguish reached steps from skipped work', () => {
  const trace = ['intake', 'clarify', 'plan', 'approve_plan', 'fetch', 'stop'].map((node) => ({
    node,
    event: 'start',
  }))
  assert.deepEqual(
    stages(trace, undefined, true).map((s) => s.state),
    ['done', 'done', 'done', 'skipped', 'skipped'],
  )
  assert.equal(stages(trace.slice(0, 3), { kind: 'approve_plan' })[1].state, 'active')
})
test('separate currency, counts and percentages without consuming commas', () => {
  assert.deepEqual(
    fragments('₹14.5 LPA, 7 of 59 (12%)').filter((_, i) => i % 2),
    ['₹14.5 LPA', '7', '59', '12%'],
  )
  const facts = [
    { text: 'SQL: in 12 of 22', evidence_ids: ['job'] },
    { text: 'Python: in 12 of 22', evidence_ids: ['other'] },
  ]
  assert.equal(candidates(facts, '12', 'SQL appears in 12')[0].evidence_ids[0], 'job')
  assert.equal(candidates(facts, '12', '12 mentions').length, 2)
  assert.equal(candidates(facts, '12%', '12% listed pay').length, 0)
})
test('never open an untrusted protocol', () => {
  assert.equal(safeLink('javascript:void(0)'), null)
  assert.equal(safeLink('https://example.org/jobs?jk=id'), 'https://example.org/jobs?jk=id')
})
test('remembered suggestions and answered questions survive reload', () => {
  assert.deepEqual(
    thread([
      { type: 'request', text: 'Analyst' },
      { type: 'pause', kind: 'clarify', payload: { questions: ['Where?'] } },
      { type: 'answer', value: ['India'] },
    ]),
    [{ user: 'Analyst' }, { agent: 'Where?' }, { user: 'India' }],
  )
  assert.deepEqual(
    thread([
      { type: 'request', text: 'Analyst' },
      { type: 'pause', kind: 'clarify', payload: { questions: ['Which city?', 'What level?'] } },
      { type: 'answer', value: ['Pune', 'Senior'] },
    ])[1],
    { agent: 'Which city?\nWhat level?' },
  )
})

test('preference labels and incomplete titles use plain language', () => {
  assert.equal(
    preferenceLabel('clarifications', 'role:analyst', 'Data Analyst'),
    'Suggested answer for “analyst”: Data Analyst',
  )
  assert.equal(
    preferenceLabel('prefs', 'country_code', 'gb'),
    'Search in the UK unless you name a place',
  )
  assert.equal(
    preferenceLabel('prefs', 'country_code', 'se'),
    'Search in Sweden unless you name a place',
  )
  assert.equal(preferenceLabel('prefs', 'currency', 'INR'), 'Show pay in INR')
  assert.equal(reportTitle(undefined, 'CEO · location needed'), 'CEO · location needed')
  assert.equal(reportTitle(), 'Market brief')
})
test('the recording check and approval read current fields including remote', () => {
  const f = new FormData()
  f.set('location', 'Bangalore')
  f.set('days', '30')
  f.set('remote', 'on')
  assert.equal(planFields(f, ['Analyst']).remote, true)
  f.delete('remote')
  f.set('location', 'London')
  const edited = planFields(f, ['Data Analyst'])
  assert.equal(edited.location, 'London')
  assert.equal(edited.remote, false)
  assert.equal(edited.max_days_old, 30)
  assert.deepEqual(edited.title_variants, ['Data Analyst'])
})

test('counts read naturally in the singular and the plural', () => {
  assert.equal(plural(1, 'posting'), '1 posting')
  assert.equal(plural(0, 'job API call'), '0 job API calls')
  assert.equal(plural(7, 'stated salary'), '7 stated salaries')
  assert.equal(plural(2, 'day'), '2 days')
})
test('gallery rows give the sample size and the date it was saved', () => {
  const row = { id: 'a', title: 'Data Analyst, Bangalore', pages: 3 }
  assert.equal(
    sampleLine({ ...row, postings: 30, recorded_at: '2026-12-12T21:50:33+00:00' }),
    '30 job ads · saved ' +
      new Intl.DateTimeFormat(undefined, {
        day: 'numeric',
        month: 'short',
        timeZone: 'UTC',
      }).format(new Date('2026-12-12T21:50:33Z')),
  )
  assert.equal(sampleLine({ ...row, postings: 1, recorded_at: null }), '1 job ad')
  assert.equal(sampleLine({ ...row, postings: null, recorded_at: null }), '')
})
test('trace steps are named for what they did, not their function', () => {
  assert.equal(stepName('analyse_batch'), 'Read the postings')
  assert.equal(stepName('approve_plan'), 'Waited for your approval')
  assert.equal(stepName('new_node'), 'new node')
})

test('api() reports unreachable servers and non-JSON replies in plain words', async () => {
  const real = globalThis.fetch
  try {
    globalThis.fetch = async () => {
      throw new TypeError('Failed to fetch')
    }
    await assert.rejects(api('/x'), /could not be reached/)
    globalThis.fetch = async () => new Response('<html>Bad gateway</html>', { status: 502 })
    await assert.rejects(api('/x'), /answered 502/)
    globalThis.fetch = async () => new Response('', { status: 200 })
    await assert.rejects(api('/x'), /unreadable response/)
  } finally {
    globalThis.fetch = real
  }
})

test('the email text gets this page as its link, wherever the brief marks it', () => {
  const text = 'Bottom line\n- Offer around ₹14.8 LPA\n\nFull brief: {link}\n'
  assert.equal(
    emailBody(text, 'https://scout.example/?sample=abc'),
    'Bottom line\n- Offer around ₹14.8 LPA\n\nFull brief: https://scout.example/?sample=abc\n',
  )
})
test('the report bar says where the data came from, in plain words', () => {
  assert.equal(dataLabel(false, false, '2026-12-12T21:50:33Z'), 'Saved data · 12 Dec')
  assert.equal(dataLabel(false, true, '2026-12-12T21:50:33Z'), 'Live data · 12 Dec')
  assert.equal(dataLabel(true, false, null), 'Synthetic example')
})
test('the plan reads as one sentence before any field is shown', () => {
  const plan = {
    title_variants: ['data analyst', 'business intelligence analyst'],
    location: 'Bangalore',
    country_code: 'in',
    location_scope: 'city',
    remote: false,
    max_days_old: 30,
    target_postings: 100,
    rationale: 'r',
  }
  assert.equal(
    planSummary(plan),
    'Data analyst and business intelligence analyst ads in Bangalore, posted in the last 30 days',
  )
  assert.equal(
    planSummary({
      ...plan,
      title_variants: ['software engineer'],
      location: 'Texas',
      location_scope: 'region',
      remote: true,
      max_days_old: 1,
    }),
    'Remote software engineer ads across Texas, posted in the last day',
  )
})

test('a failed analysis pause reads as its message and sits in the Analysis stage', () => {
  const message =
    "Found 21 ads but couldn't analyse them right now (the AI models are at capacity)."
  const pause = {
    id: 'p',
    title: '',
    topics: [],
    kind: 'analysis_failed',
    payload: { message, retry_note: '', ads: [], attempt: 0 },
  }
  assert.equal(pauseLine(pause), message)
  const trace = [{ node: 'merge', event: 'finish', message: '', at: '', invocation: '' }]
  const analysis = stages(trace, pause).find((s) => s.name === 'Analysis')
  assert.equal(analysis.state, 'active')
  assert.equal(stepName('analysis_failed'), 'Could not read the ads')
})

const ev = (invocation, node, event, extra = {}) => ({
  invocation,
  node,
  event,
  message: '',
  at: '2026-12-13T10:00:00Z',
  ...extra,
})
test('a pause and its resume are one trace row that shows the answer given', () => {
  const lines = [
    ev('a', 'intake', 'start', { say: 'Reading your request.' }),
    ev('a', 'intake', 'model', { model: 'groq:x', latency_ms: 900 }),
    ev('a', 'intake', 'finish', { status: 'done', latency_ms: 950 }),
    ev('b', 'clarify', 'start'),
    ev('b', 'clarify', 'finish', { status: 'paused', latency_ms: 1 }),
    ev('c', 'clarify', 'start'),
    ev('c', 'clarify', 'finish', { status: 'done', latency_ms: 2 }),
    ev('i', 'intake', 'start'),
    ev('i', 'intake', 'finish', { status: 'done', latency_ms: 600 }),
    ev('d', 'plan', 'start'),
    ev('d', 'plan', 'reasoning', { say: 'BI analysts do the same work.' }),
    ev('d', 'plan', 'finish', { status: 'done', latency_ms: 800 }),
    ev('e', 'approve_plan', 'start'),
    ev('e', 'approve_plan', 'finish', { status: 'paused', latency_ms: 1 }),
  ]
  const rows = traceRows(lines, ['Bangalore'])
  assert.deepEqual(
    rows.map((r) => [r.label, r.state, r.answer]),
    [
      ['Read your request', 'done', undefined],
      ['Asked you a question', 'done', 'Bangalore'],
      ['Read your answer', 'done', undefined],
      ['Planned the searches', 'done', undefined],
      ['Waited for your approval', 'waiting', undefined],
    ],
  )
  assert.equal(rows[1].ms, 2, 'the time waiting for you is not counted')
  assert.deepEqual(rows[3].says, [{ text: 'BI analysts do the same work.', reasoning: true }])
  assert.deepEqual(
    rows[0].details.map((d) => d.event),
    ['model'],
    'model names and timings go to Technical details',
  )
  for (const row of rows) assert.match(row.label, /^[A-Z][a-z ]+$/, 'sentence case')
})
test('answers are the user turns that follow an agent question', () => {
  const turns = [
    { user: 'Analyst' },
    { agent: 'Which city?' },
    { user: 'Pune' },
    { agent: 'Search plan' },
    { user: 'Approved search plan' },
  ]
  assert.deepEqual(pauseAnswers(turns), ['Pune', 'Approved search plan'])
})
test('the mark is still when idle, pulses thinking, sweeps searching, settles when done', () => {
  const at = (node) => [ev('x', node, 'start')]
  assert.equal(agentState(at('plan'), false, false), 'idle')
  assert.equal(agentState(at('plan'), true, false), 'thinking')
  assert.equal(agentState(at('fetch'), true, false), 'searching')
  assert.equal(agentState(at('broaden'), true, false), 'searching')
  assert.equal(agentState(at('render'), false, true), 'done')
})
test('live narration starts after the last pause and says each sentence once', () => {
  const lines = [
    ev('a', 'intake', 'start', { say: 'Reading your request.' }),
    ev('b', 'clarify', 'finish', { status: 'paused' }),
    ev('c', 'fetch', 'fallback', { say: 'A backup took over.' }),
    ev('c', 'fetch', 'tool', { say: 'Searched for x.' }),
    ev('c', 'fetch', 'fallback', { say: 'A backup took over.' }),
    ev('c', 'fetch', 'model', { model: 'groq:x' }),
  ]
  assert.deepEqual(liveNarration(lines), [
    { text: 'A backup took over.', reasoning: false },
    { text: 'Searched for x.', reasoning: false },
  ])
})
test('the agent mark animates transform and opacity only, under 2s, and is still under reduced motion', () => {
  const css = readFileSync(new URL('../app/style.css', import.meta.url), 'utf8')
  const frames = [...css.matchAll(/@keyframes mark-[a-z]+ \{([\s\S]*?)\n\}/g)].map((m) => m[1])
  assert.equal(frames.length, 3)
  for (const body of frames)
    for (const [, prop] of body.matchAll(/([a-z-]+):/g))
      assert.ok(['transform', 'opacity'].includes(prop), prop + ' is animated')
  for (const [, seconds] of css.matchAll(/animation: mark-[a-z]+ ([\d.]+)s/g))
    assert.ok(Number(seconds) < 2, seconds + 's loop')
  const reduced = css.slice(css.indexOf('@media (prefers-reduced-motion: reduce)'))
  assert.match(reduced, /\.agent-mark \.bar \{\s*animation: none !important;/)
})

import { marketArt, visits, rememberVisit } from '../app/model.ts'

test('landmarks follow the parsed location and never substitute another city', () => {
  for (const location of ['Bengaluru', 'Bangalore (remote)', 'Bangalore + 2 elsewhere in India'])
    assert.equal(marketArt(location), 'bangalore')
  assert.equal(marketArt('New York'), 'new-york')
  assert.equal(marketArt('London'), 'london')
  assert.equal(marketArt('India (country-wide, remote)'), 'world')
  assert.equal(marketArt('Londonderry'), 'world')
  for (const file of ['world', 'bangalore', 'london', 'new-york']) {
    const svg = readFileSync(new URL('../public/' + file + '.svg', import.meta.url), 'utf8')
    assert.match(svg, /id="dark"/)
    assert.doesNotMatch(svg, /<script|href=/)
  }
})
test('recent briefs are deduplicated, bounded and restricted to internal identifiers', () => {
  const row = { type: 'sample', role: 'Data Analyst', location: 'Bangalore', id: 'a'.repeat(16) }
  assert.deepEqual(visits('broken'), [])
  assert.deepEqual(
    visits(JSON.stringify([null, { ...row, type: 'external' }, { ...row, id: '../secret' }, row])),
    [row],
  )
  assert.deepEqual(rememberVisit([row], row), [row])
  assert.equal(rememberVisit(Array(25).fill({ ...row, id: 'b'.repeat(16) }), row).length, 20)
})

import { featuredMarkets } from '../app/model.ts'

test('the home cards prefer distinct landmarks and preserve actual sample identifiers', () => {
  const items = [
    'Intern, remote, India',
    'Data Analyst, Bangalore',
    'AI Engineer, Bangalore',
    'Data Analyst, London',
    'Software Engineer, New York',
  ].map((title, id) => ({ title, id }))
  const cards = featuredMarkets(items)
  assert.deepEqual(
    cards.map((c) => c.item.id),
    [1, 3, 4],
  )
  assert.deepEqual(
    cards.map((c) => c.art),
    ['bangalore', 'london', 'new-york'],
  )
  assert.equal(featuredMarkets(items.slice(0, 2))[1].location, 'remote, India')
  assert.deepEqual(featuredMarkets([]), [])
})

test('search motion respects accessibility settings and releases animation work', () => {
  const waves = readFileSync(new URL('../app/Waves.tsx', import.meta.url), 'utf8')
  assert.match(waves, /prefers-reduced-motion: reduce/)
  assert.match(waves, /Pause background motion/)
  assert.match(waves, /if \(!active\) return/)
  assert.match(waves, /if \(document.hidden\) return/)
  assert.match(waves, /cancelAnimationFrame\(frame\)/)
  const css = readFileSync(new URL('../app/style.css', import.meta.url), 'utf8')
  assert.doesNotMatch(css, /main:not\(\.full\) \.illustration\s*\{/)
})

test('client-facing screens never use statistics jargon', () => {
  // The brief's plain-language rule (validate.JARGON) applies to the dashboard too.
  for (const file of ['Overview.tsx', 'Report.tsx', 'Thread.tsx', 'Search.tsx', 'page.tsx']) {
    const source = readFileSync(new URL('../app/' + file, import.meta.url), 'utf8')
    assert.doesNotMatch(source, /percentile|quartile|\bIQR\b|middle 50%/i, file)
  }
})

test('a finished run stays beside its chat until the user opens the dashboard', () => {
  const run = { brief: true, busy: false, paused: false, sample: false, wide: false }
  assert.equal(dashboard(run), false)
  assert.equal(dashboard({ ...run, wide: true }), true)
  // A saved brief has no chat of this session, so it opens as the dashboard.
  assert.equal(dashboard({ ...run, sample: true }), true)
  // While the agent works, waits on an answer or has no brief, the chat always shows.
  assert.equal(dashboard({ ...run, wide: true, busy: true }), false)
  assert.equal(dashboard({ ...run, wide: true, paused: true }), false)
  assert.equal(dashboard({ ...run, wide: true, brief: false }), false)
})

test('the brief toggles between the dashboard and the chat beside it', () => {
  const report = readFileSync(new URL('../app/Report.tsx', import.meta.url), 'utf8')
  const page = readFileSync(new URL('../app/page.tsx', import.meta.url), 'utf8')
  assert.match(report, /'Back to chat' : 'Open dashboard'/)
  assert.match(page, /Open dashboard <Icon name="dashboard" \/>/)
})
