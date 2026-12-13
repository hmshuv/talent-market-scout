export type Sample = {
  title: string
  id: string
  pages: number
  postings: number | null
  recorded_at: string | null
}
export type Catalog = { samples: Sample[]; configured: boolean; live: boolean }
export type Plan = {
  title_variants: string[]
  location: string
  country_code: string
  location_scope: string
  remote: boolean
  max_days_old: number
  target_postings: number
  rationale: string
}
export type Recordings = {
  recorded: string[]
  missing: string[]
  nothing_recorded: boolean
  alternatives: { text: string; edits: Partial<Plan> }[]
}
export type Pause = { id: string; title: string; topics: string[] } & (
  | { kind: 'clarify'; payload: { questions: string[]; options: string[][]; round: number } }
  | {
      kind: 'approve_plan'
      payload: { saved: Record<string, string>; plan: Plan; recordings: Recordings | null }
    }
)
export type Line = {
  node: string
  event: string
  message: string
  at: string
  invocation: string
  latency_ms?: number
  model?: string
  tool?: string
  args?: unknown
  credits?: number
  status?: string
}
export type Count = { label: string; share: number; count: number; evidence_ids: string[] }
type Evidence = {
  title: string
  company: string | null
  url: string | null
  source: string
  age: number | null
}
type Pay = {
  sample_size: number
  currency: string
  median: number | null
  p25: number | null
  p75: number | null
  evidence_ids: string[]
  disclosure_rate: number
  disclosed_ids: string[]
  /** Intern stipends are shown per month; the stored figures stay annual. */
  period: 'annual' | 'monthly'
}
type Metrics = {
  demand: {
    relevant_count: number
    unique_employers: number
    market_size: number | null
    market_query: string | null
    dated_count: number
    posted_within: Count[]
    top_employers: Count[]
    evidence_ids: string[]
    as_of: string | null
  }
  skills: {
    with_skills_count: number
    with_skills_ids: string[]
    top_skills: Count[]
    basis: string
  }
  pay: Pay
  conversion: { mentions: Count; analysed_count: number } | null
  coverage: Record<string, { eligible: boolean; caveat?: string; gap_note?: string }>
  confidence: Record<string, { level: string; reason: string }>
}
type Citation = {
  statement: string
  dimension: string
  confidence: string
  confidence_reason: string
  evidence_ids: string[]
  source?: string
  query?: string
}
type Notes = {
  source_split: Record<string, number>
  assumptions: string[]
  searches: string[]
  data_gaps: string[]
  warnings: string[]
}
export type Brief = {
  role: string
  location: string
  summary: string
  generated_at: string
  insights: Citation[]
  run_notes: Notes
  hiring_outlook: {
    label: string | null
    /** At Low confidence the label is Competitive; this says which way it leans. */
    lean: 'favourable' | 'hard to fill' | null
    reason: string
    caveat: string
    confidence: string
  }
  recommendations: {
    suggested_title: string
    title_note: string
    lead_skills: string[]
    ad_tips: { text: string; evidence_ids: string[] }[]
  }
}
export type Fact = { text: string; evidence_ids: string[]; query: string | null }
export type Confidence = 'High' | 'Medium' | 'Low'
export type Tile = {
  label: string
  value: string
  caption: string
  evidence_ids: string[]
  confidence: Confidence | null
}
export type StripMark = { label: string; value: string; at: number; evidence_ids: string[] }
export type PayStrip = {
  title: string
  marks: StripMark[]
  band: [number, number]
  description: string
}
export type SkillBar = {
  label: string
  count: number
  share: number
  category: string
  evidence_ids: string[]
}
export type SkillChart = { bars: SkillBar[]; more: SkillBar[]; base: string }
export type EmployerChart = { bars: Count[]; note: string | null }
export type Change = { text: string; evidence_ids: string[] }
export type Report = {
  trace?: Line[]
  facts: Fact[]
  synthetic: boolean
  weeks: { label: string; ids: string[] }[]
  salary: string[]
  fresh: string | null
  disclosure: string
  metrics: Metrics
  tiles: Tile[]
  pay_strip: PayStrip | null
  skill_chart: SkillChart | null
  employer_chart: EmployerChart
  changes: Change[]
  categories: Record<string, string>
  evidence: Record<string, Evidence>
  brief?: Brief
  markdown?: string
}
export type HistoryItem =
  | { type: 'request'; text: string }
  | ({ type: 'pause' } & Pause)
  | { type: 'answer'; value: string[] | Partial<Plan> | 'approve' | { remove_default: string } }
export type Result = Report & {
  title?: string
  mode: string
  cursor: number
  partial?: Report
  history: HistoryItem[]
  stop?: { message: string; example_requests: string[]; understood: string[]; missing: string[] }
  status: string
  trace: Line[]
  pause?: Pause
  request?: { raw_text: string }
}
export type EventData =
  | { type: 'parsed'; title: string }
  | ({ type: 'trace' } & Line)
  | ({ type: 'pause' } & Pause)
  | ({ type: 'metrics' } & Report)
  | { type: 'failed' | 'progress'; message: string }
  | { type: 'complete' | 'cancelled' }
  | { type: 'fetched'; count: number }

export class MissingRecording extends Error {
  readonly check: Recordings
  constructor(check: Recordings) {
    super('No recordings match the edited plan.')
    this.check = check
  }
}
/** What the agent asked at a pause, as the thread shows it: one clarify question per line. */
export function pauseLine(pause: Pause) {
  return pause.kind === 'clarify'
    ? pause.payload.questions.join('\n')
    : 'Search plan · ' + pause.payload.plan.title_variants.join(', ')
}
export function thread(items: HistoryItem[]) {
  const turns: { agent?: string; user?: string }[] = []
  for (const [i, item] of items.entries()) {
    if (item.type === 'request') turns.push({ user: item.text })
    if (item.type === 'pause' && items[i + 1]?.type === 'answer')
      turns.push({ agent: pauseLine(item) })
    if (item.type === 'answer')
      turns.push({
        user: Array.isArray(item.value)
          ? item.value.join(' · ')
          : typeof item.value === 'object' && 'remove_default' in item.value
            ? 'Removed saved preference'
            : 'Approved search plan',
      })
  }
  return turns
}

export async function api<T>(
  url: string,
  body?: unknown,
  method = body ? 'POST' : 'GET',
): Promise<T> {
  let response: Response
  try {
    response = await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new Error('The server could not be reached. Check your connection and try again.')
  }
  // A proxy error page or an empty body is not JSON; say what happened instead of a parse error.
  const data = await response.json().catch(() => undefined)
  if (data === undefined)
    throw new Error(
      response.ok
        ? 'The server sent an unreadable response. Try again.'
        : `The server answered ${response.status}${response.statusText ? ' ' + response.statusText : ''}. Try again shortly.`,
    )
  if (!response.ok && data.detail?.nothing_recorded) throw new MissingRecording(data.detail)
  if (!response.ok)
    throw new Error(
      typeof data.detail === 'string' ? data.detail : 'Check the request and try again.',
    )
  return data
}

export function stages(trace: Line[], pause?: Pause, ended = false) {
  const groups: Record<string, string[]> = {
    Intake: ['intake', 'clarify'],
    Plan: ['plan', 'approve_plan'],
    Search: ['fetch', 'broaden'],
    Analysis: ['analyse_batch', 'merge', 'compute_metrics'],
    Brief: ['write_brief', 'render'],
  }
  const end = trace.at(-1)
  return Object.entries(groups).map(([name, nodes]) => {
    const started = trace.some((t) => nodes.includes(t.node) && t.event === 'start')
    const active = pause ? nodes.includes(pause.kind) : end && nodes.includes(end.node)
    const state = !ended && active ? 'active' : started ? 'done' : ended ? 'skipped' : 'pending'
    return { name, state }
  })
}
export function preferenceLabel(space: string, key: string, value: string | string[]) {
  const label = Array.isArray(value) ? value.join(', ') : value
  if (space === 'clarifications')
    return 'Suggested answer for “' + key.slice(key.indexOf(':') + 1) + '”: ' + label
  const countries: Record<string, string> = { in: 'India', gb: 'the UK', us: 'the US' }
  const phrases: Record<string, string> = {
    country_code: 'Search in ' + (countries[label] ?? label) + ' unless you name a place',
    work_mode: 'Look for ' + label + ' roles unless you say otherwise',
    seniority: 'Assume ' + label + ' level unless you name one',
    currency: 'Show pay in ' + label,
    sources: 'Search ' + label + ' only',
  }
  return phrases[key] ?? label
}
export function reportTitle(sample?: string, scope?: string) {
  return sample || scope || 'Market brief'
}
export function planFields(form: FormData, titles: string[]) {
  return {
    title_variants: titles,
    location: String(form.get('location')),
    location_scope: form.get('scope'),
    country_code: form.get('country'),
    remote: form.has('remote'),
    max_days_old: Number(form.get('days')),
    target_postings: Number(form.get('target')),
  }
}
/** '1 posting', '2 postings', '1 salary', '3 salaries': counts read naturally. */
export function plural(count: number, noun: string) {
  if (count === 1) return '1 ' + noun
  const word = /[^aeiou]y$/.test(noun) ? noun.slice(0, -1) + 'ies' : noun + 's'
  return count.toLocaleString() + ' ' + word
}
const recordedFormat = new Intl.DateTimeFormat(undefined, {
  day: 'numeric',
  month: 'short',
  timeZone: 'UTC',
})
/** A gallery row's subtitle: '30 postings · recorded 12 Dec'. */
export function sampleLine(sample: Sample) {
  const parts = []
  if (sample.postings != null) parts.push(plural(sample.postings, 'posting'))
  if (sample.recorded_at)
    parts.push('recorded ' + recordedFormat.format(new Date(sample.recorded_at)))
  return parts.join(' · ')
}
const STEP_NAMES: Record<string, string> = {
  intake: 'Read your request',
  clarify: 'Asked you a question',
  plan: 'Planned the searches',
  approve_plan: 'Waited for your approval',
  fetch: 'Searched job sources',
  broaden: 'Widened the search',
  analyse_batch: 'Read the postings',
  merge: 'Combined the readings',
  compute_metrics: 'Computed the figures',
  write_brief: 'Wrote the brief',
  render: 'Saved the brief',
  stop: 'Stopped the search',
}
/** The trace in plain words: what each step did, never its function name. */
export function stepName(node: string) {
  return STEP_NAMES[node] ?? node.replaceAll('_', ' ')
}

export function safeLink(link: string | null) {
  return link && /^https?:\/\//i.test(link) ? link : null
}
export function download(name: string, text: string) {
  const a = document.createElement('a')
  a.download = name
  a.href = URL.createObjectURL(
    new Blob([text], { type: name.endsWith('md') ? 'text/markdown' : 'application/json' }),
  )
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

// A number can occur in several facts. Preserve those alternatives instead of assigning
// every number in a sentence to whichever noun happens to appear first.
const tokens = /(\d{4}-\d{2}-\d{2}|[₹$£]?\d+(?:,\d+)*(?:\.\d+)?(?:%| LPA|k)?)/g
export function fragments(text: string) {
  return text.split(tokens)
}
export function candidates(facts: Fact[], printed: string, sentence: string) {
  const options = facts.filter((f) =>
    fragments(f.text).some((v, i) => i % 2 === 1 && v === printed),
  )
  const mentioned = options.filter((f) => {
    const [subject] = f.text.split(':')
    return subject.length > 2 && sentence.toLowerCase().includes(subject.toLowerCase())
  })
  return mentioned.length ? mentioned : options
}
