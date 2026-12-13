import test from 'node:test'
import assert from 'node:assert/strict'
import {
  candidates,
  fragments,
  stages,
  thread,
  safeLink,
  preferenceLabel,
  reportTitle,
  planFields,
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
})

test('preference labels and incomplete titles use plain language', () => {
  assert.equal(
    preferenceLabel('clarifications', 'role:analyst', 'Data Analyst'),
    'When you say ‘analyst’, I’ll suggest Data Analyst.',
  )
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
