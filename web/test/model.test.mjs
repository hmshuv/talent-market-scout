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
} from '../app/model.ts'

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
  const message = "Found 21 ads but couldn't analyse them right now (the AI models are at capacity)."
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
