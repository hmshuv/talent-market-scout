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
export type Ad = {
  id: string
  title: string
  company: string | null
  location: string | null
  url: string | null
}
export type Pause = { id: string; title: string; topics: string[] } & (
  | { kind: 'clarify'; payload: { questions: string[]; options: string[][]; round: number } }
  | {
      kind: 'approve_plan'
      payload: {
        saved: Record<string, string>
        plan: Plan
        recordings: Recordings | null
        countries: { code: string; name: string }[]
        sources_note: string
      }
    }
  | {
      kind: 'analysis_failed'
      payload: { message: string; retry_note: string; ads: Ad[]; attempt: number }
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
  /** The event in plain words (scout/narrate.py); absent for technical-only events. */
  say?: string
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
    /** What the label means in practice: fixed text per label and lean, chosen by code. */
    implication: string
  }
  recommendations: {
    suggested_title: string
    title_note: string
    lead_skills: string[]
    ad_tips: { text: string; evidence_ids: string[] }[]
    skill_tiers: Tiers | null
    channels: Finding | null
  }
  /** What to offer, how hard, what to lead the ad with: three lines built by code. */
  bottom_line: Finding[]
}
export type Fact = { text: string; evidence_ids: string[]; query: string | null }
/** A sentence built by code from the metrics, with the postings behind it. */
export type Finding = { key: string; text: string; evidence_ids: string[] }
export type Tiers = {
  must_have: Count[]
  common: Count[]
  differentiators: Count[]
  base: number
  caveat: string | null
}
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
  tier: 'Must-have' | 'Common' | 'Differentiator'
}
export type SkillChart = { bars: SkillBar[]; more: SkillBar[]; base: string }
export type EmployerChart = { bars: Count[]; note: string | null }
export type ChannelChart = { headline: string; bars: Count[]; evidence_ids: string[] }
export type Change = { text: string; evidence_ids: string[] }
export type Report = {
  country?: string | null
  activity?: { label: string; ids: string[] }[]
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
  channel_chart: ChannelChart | null
  /** Each metric family's confidence reason in plain words (the JSON keeps the technical). */
  reasons: Record<string, string>
  changes: Change[]
  categories: Record<string, string>
  evidence: Record<string, Evidence>
  brief?: Brief
  markdown?: string
  /** 'We read 96 job ads; Adzuna lists 201 live ads for this search.' */
  scale?: string
  /** Plain text for an email; {link} marks where the brief's address goes. */
  email?: string
  /** A job-ad template filled by code from the facts. */
  ad_starter?: string
  plain?: { insights: string[]; outlook: string; notes: string[] }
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
  stop?: {
    message: string
    example_requests: string[]
    understood: string[]
    missing: string[]
    ads?: Ad[]
  }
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
  if (pause.kind === 'clarify') return pause.payload.questions.join('\n')
  if (pause.kind === 'analysis_failed') return pause.payload.message
  return 'Search plan · ' + pause.payload.plan.title_variants.join(', ')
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
    Analysis: ['analyse_batch', 'merge', 'analysis_failed', 'compute_metrics'],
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
  const phrases: Record<string, string> = {
    country_code: 'Search in ' + countryName(label) + ' unless you name a place',
    work_mode: 'Look for ' + label + ' roles unless you say otherwise',
    seniority: 'Assume ' + label + ' level unless you name one',
    currency: 'Show pay in ' + label,
    sources: 'Search ' + label + ' only',
  }
  return phrases[key] ?? label
}
// Names read in a sentence ('Search in the UK'); every other code uses the browser's own
// region names, so a new country in the knowledge base needs no change here.
const IN_SENTENCE: Record<string, string> = { gb: 'the UK', us: 'the US', ae: 'the UAE' }
export function countryName(code: string) {
  if (IN_SENTENCE[code]) return IN_SENTENCE[code]
  try {
    return new Intl.DisplayNames(['en'], { type: 'region' }).of(code.toUpperCase()) ?? code
  } catch {
    return code // not a region code the browser knows: show it as given
  }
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
/** A gallery row's subtitle: '30 job ads · saved 12 Dec'. */
export function sampleLine(sample: Sample) {
  const parts = []
  if (sample.postings != null) parts.push(plural(sample.postings, 'job ad'))
  if (sample.recorded_at) parts.push('saved ' + recordedFormat.format(new Date(sample.recorded_at)))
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
  analysis_failed: 'Could not read the ads',
  compute_metrics: 'Computed the figures',
  write_brief: 'Wrote the brief',
  render: 'Saved the brief',
  stop: 'Stopped the search',
}
/** One step of the trace as the client reads it: a pause and its resume are one row. */
export type TraceRow = {
  id: string
  node: string
  label: string
  state: 'running' | 'waiting' | 'done' | 'failed'
  ms?: number
  says: { text: string; reasoning: boolean }[]
  answer?: string
  /** Every event of the step, for 'Technical details': models, timings, caches, arguments. */
  details: Line[]
}
const QUIET = new Set(['start', 'finish', 'tool_latency'])
/** Group events by node invocation; a paused node and the run that resumes it are merged
 * into one row carrying the answer given (answers in the order they were given). */
export function traceRows(lines: Line[], answers: string[] = []): TraceRow[] {
  const groups = new Map<string, Line[]>()
  for (const line of lines)
    groups.set(line.invocation, [...(groups.get(line.invocation) ?? []), line])
  const rows: TraceRow[] = []
  let answered = 0
  for (const [id, items] of groups) {
    const end = items.find((i) => i.event === 'finish')
    const last = rows.at(-1)
    const resumes = last?.state === 'waiting' && last.node === items[0].node
    const row: TraceRow = resumes
      ? last!
      : {
          id,
          node: items[0].node,
          label:
            items[0].node === 'intake' && last?.node === 'clarify'
              ? 'Read your answer'
              : stepName(items[0].node),
          state: 'running',
          says: [],
          details: [],
        }
    if (resumes) row.answer = answers[answered++]
    row.details.push(...items.filter((i) => !QUIET.has(i.event)))
    for (const said of spoken(items))
      if (!row.says.some((s) => s.text === said.text)) row.says.push(said)
    row.state = !end
      ? 'running'
      : end.status === 'paused'
        ? 'waiting'
        : end.status === 'failed'
          ? 'failed'
          : 'done'
    if (end && end.status !== 'paused') row.ms = (row.ms ?? 0) + (end.latency_ms ?? 0)
    if (!resumes) rows.push(row)
  }
  return rows
}
/** The answers a user gave to pauses, in order: each user turn that follows an agent turn. */
export function pauseAnswers(turns: { user?: string; agent?: string }[]) {
  return turns.flatMap((t, i) => (t.user && turns[i - 1]?.agent ? [t.user] : []))
}
export type AgentState = 'idle' | 'thinking' | 'searching' | 'done'
const SEARCHING = new Set(['fetch', 'broaden'])
/** The mark's state: still when idle or waiting for you, a pulse while thinking, a sweep while
 * searching job sources, settling into a chart once the brief is done. */
export function agentState(lines: Line[], working: boolean, done: boolean): AgentState {
  if (done) return 'done'
  if (!working) return 'idle'
  const current = lines.findLast((l) => l.event === 'start')?.node
  return current && SEARCHING.has(current) ? 'searching' : 'thinking'
}
/** What the agent is saying now: the narration since the last pause, newest last. */
export function liveNarration(lines: Line[]) {
  const paused = lines.findLastIndex((l) => l.event === 'finish' && l.status === 'paused')
  return spoken(lines.slice(paused + 1))
}
/** The narration of these events, each sentence once (a fallback repeats on every call). */
function spoken(lines: Line[]) {
  const seen = new Set<string>()
  return lines.flatMap((l) =>
    l.say && !seen.has(l.say) && seen.add(l.say)
      ? [{ text: l.say, reasoning: l.event === 'reasoning' }]
      : [],
  )
}

/** The trace in plain words: what each step did, never its function name. */
export function stepName(node: string) {
  return STEP_NAMES[node] ?? node.replaceAll('_', ' ')
}

/** The email text with this page's address where the brief's link goes. */
export function emailBody(text: string, url: string) {
  return text.replaceAll('{link}', url)
}
const shortDate = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric',
  month: 'short',
  timeZone: 'UTC',
})
/** 'Saved data · 12 Dec', 'Live data · 12 Dec', 'Synthetic example · 12 Dec'. */
export function dataLabel(synthetic: boolean, live: boolean, date?: string | null) {
  const kind = synthetic ? 'Synthetic example' : live ? 'Live data' : 'Saved data'
  return date ? kind + ' · ' + shortDate.format(new Date(date)) : kind
}
const SCOPES: Record<string, string> = { city: 'in', region: 'across', country: 'across' }
/** The plan in one line: 'Data analyst and BI analyst ads in Bangalore, posted in the last 30
 * days'. The fields behind it appear only when the user chooses to edit. */
export function planSummary(plan: Plan) {
  const titles = plan.title_variants
  const named =
    titles.length > 1 ? titles.slice(0, -1).join(', ') + ' and ' + titles.at(-1) : titles[0]
  const what = (plan.remote ? 'remote ' : '') + (named || 'job')
  const days = plan.max_days_old === 1 ? 'day' : plural(plan.max_days_old, 'day')
  return (
    what.charAt(0).toUpperCase() +
    what.slice(1) +
    ' ads ' +
    (SCOPES[plan.location_scope] ?? 'in') +
    ' ' +
    plan.location +
    ', posted in the last ' +
    days
  )
}
/** The clipboard API, or a hidden text area where it is unavailable (plain http). */
export async function copy(text: string) {
  if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text)
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.append(area)
  area.select()
  const ok = document.execCommand('copy')
  area.remove()
  if (!ok) throw new Error('Copy failed')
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

/** History holds only parsed labels and local identifiers, never prompts or ad text. */
export type Visit = { type: 'run' | 'sample'; id: string; role: string; location: string }
export function visits(raw: string | null): Visit[] {
  try {
    const rows: unknown = JSON.parse(raw || '[]')
    if (!Array.isArray(rows)) return []
    return rows
      .filter(
        (row) =>
          row &&
          (row.type === 'run' || row.type === 'sample') &&
          typeof row.id === 'string' &&
          /^[a-f0-9]{16,32}$/.test(row.id) &&
          typeof row.role === 'string' &&
          typeof row.location === 'string',
      )
      .slice(0, 20)
  } catch {
    return []
  }
}
export function rememberVisit(rows: Visit[], current: Visit) {
  return [current, ...rows.filter((row) => row.id !== current.id)].slice(0, 20)
}

/** Keep the illustration local to the place it depicts, including alternate city names. */
export function marketArt(location: string) {
  if (/^(bangalore|bengaluru)\b/i.test(location)) return 'bangalore'
  if (/^london\b/i.test(location)) return 'london'
  if (/^(new york|nyc)\b/i.test(location)) return 'new-york'
  return 'world'
}

/** Show different skylines first, filling vacancies with other real recordings. */
export function featuredMarkets(items: Sample[]) {
  const cards = items.map((item) => {
    const [role, ...parts] = item.title.split(', ')
    const location = parts.join(', ')
    return { item, role, location, art: marketArt(location) }
  })
  const selected = new Set<(typeof cards)[number]>()
  for (const art of ['bangalore', 'london', 'new-york']) {
    const card = cards.find((c) => c.art === art)
    if (card) selected.add(card)
  }
  return [...new Set([...selected, ...cards])].slice(0, 3)
}

/**
 * Whether the brief fills the page (the dashboard) or sits beside the chat.
 * A saved brief opens as the dashboard: it has no conversation of this session. A run's
 * finished brief stays beside its chat until the user widens it, so a follow-up is one
 * message away; while the agent works or waits on an answer the chat always shows.
 */
export function dashboard(view: {
  brief: boolean
  busy: boolean
  paused: boolean
  sample: boolean
  wide: boolean
}) {
  return view.brief && !view.busy && !view.paused && (view.sample || view.wide)
}
