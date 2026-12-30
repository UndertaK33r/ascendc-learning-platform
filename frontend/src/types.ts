export type WorkMode = 'learn' | 'lab' | 'chat' | 'zen'
export type LearnLayout = 'split' | 'read' | 'code'
export type LayoutMode = 'split' | 'read' | 'code'
export type ThemeMode = 'light' | 'sepia' | 'dark'
export type AIMode = 'tutor' | 'socratic' | 'review'
export type ReasoningEffort = '' | 'low' | 'medium' | 'high'
export type ZenTarget = 'course' | 'lab' | 'scratch_cpp' | 'scratch_py'

export interface HealthStatus {
  ok: boolean
  lessons: number
  sandbox: string
  ai: boolean
  ai_model: string
  ai_base: string
}

export interface ExerciseCase {
  name: string
  input?: string
}

export interface Exercise {
  language: string
  editable: string[]
  timeout_sec: number
  entry: string
  cases?: ExerciseCase[]
}

export interface Question {
  id: string
  type: 'choice' | 'text'
  prompt: string
  options?: string[]
  answer?: string
  explain?: string
}

export interface ReviewItem {
  id: string
  title: string
  source_ref: string
  scenario: string
  start_line: number
  code: string
  categories: string[]
}

export interface LessonStub {
  id: string
  title: string
  order: number
  tags?: string[]
  category: string
  summary?: string
  exercise?: Exercise | null
  has_exercise?: boolean
  quiz_count?: number
  review_count?: number
}

export interface LessonDetail extends LessonStub {
  markdown: string
  quiz?: Question[]
  review?: ReviewItem[]
}

export interface QuizAnswerState {
  id?: string
  answer: string
  correct?: boolean | null
  expected?: string
  explain?: string
  at?: string
}

export interface ReviewAnswerState {
  id?: string
  selected_lines: number[]
  category: string
  line_correct: boolean
  cat_correct: boolean
  passed: boolean
  expected_lines?: number[]
  expected_category?: string
  trigger?: string
  impact?: string
  fix?: string
  at?: string
}

export interface LessonProgress {
  status: 'todo' | 'reading' | 'done'
  runs?: number
  passed?: boolean
  code?: Record<string, string>
  quiz?: Record<string, QuizAnswerState>
  review?: Record<string, ReviewAnswerState>
  updated?: string
}

export interface LessonLoadResponse {
  lesson: LessonDetail
  starter?: Record<string, string>
  saved?: Record<string, string>
  quiz_results?: Record<string, QuizAnswerState>
  review_results?: Record<string, ReviewAnswerState>
}

export interface TestResult {
  name: string
  pass: boolean
  detail?: string
}

export interface NPUTraceEvent {
  pipe?: string
  pipeline?: string
  lane?: string
  unit?: string
  stage?: string
  op?: string
  name?: string
  kind?: string
  label?: string
  start?: number
  end?: number
  start_cycle?: number
  end_cycle?: number
  begin?: number
  finish?: number
  t0?: number
  t1?: number
  dur?: number
  duration?: number
  cycles?: number
  bytes?: number
  size?: number
  core?: string | number
  block?: string | number
  detail?: string
  desc?: string
  info?: string
  note?: string
}

export interface NPUAuditItem {
  name?: string
  rule?: string
  pass?: boolean
  ok?: boolean
  status?: string
  message?: string
  detail?: string
}

export interface NPUTraceBuffer {
  name?: string
  id?: string
  kind?: string
  type?: string
  pool?: string
  pos?: string
  position?: string
  bank?: string
  space?: string
  level?: string
  bytes?: number
  size?: number
  total_bytes?: number
  count?: number
  depth?: number
  buf_num?: number
  aligned?: boolean
}

export interface NPUTrace {
  kernel?: string
  name?: string
  arch?: string
  total_cycles?: number
  wall_cycles?: number
  cycles?: number | Record<string, number>
  tiles?: number
  max_err?: number
  cube_util?: number
  vector_util?: number
  mte_util?: number
  ub_peak_bytes?: number
  ub_cap_bytes?: number
  l1_peak_bytes?: number
  l1_cap_bytes?: number
  l0a_peak_bytes?: number
  l0a_cap_bytes?: number
  l0b_peak_bytes?: number
  l0b_cap_bytes?: number
  l0c_peak_bytes?: number
  l0c_cap_bytes?: number
  memory?: Record<string, unknown> | Array<Record<string, unknown>>
  sram?: Record<string, unknown>
  mem?: Record<string, unknown>
  buffers?: NPUTraceBuffer[]
  allocations?: NPUTraceBuffer[]
  tbufs?: NPUTraceBuffer[]
  metrics?: Record<string, number | string>
  audit?: NPUAuditItem[] | Record<string, unknown>
  checks?: NPUAuditItem[] | Record<string, unknown>
  hardware_checks?: Record<string, unknown>
  hazards?: Array<string | Record<string, unknown>>
  warnings?: Array<string | Record<string, unknown>>
  events?: NPUTraceEvent[]
  timeline?: NPUTraceEvent[]
  [key: string]: unknown
}

export interface RunResult {
  ok: boolean
  exit_code: number
  stdout: string
  stderr: string
  duration_ms: number
  timed_out: boolean
  tests: TestResult[]
  trace?: NPUTrace | null
  error?: string
}

export type LabRunMode = 'cann_sim' | 'cann_cpu'

export interface LabTemplate {
  id: string
  title: string
  level: string
  category: string
  mode?: LabRunMode
  tags?: string[]
  description: string
  challenge?: string
  highlights?: string[]
  code: string
}

export interface LabRunResult {
  ok: boolean
  compile_ok: boolean
  compile_output?: string
  exit_code: number
  stdout: string
  stderr: string
  duration_ms: number
  timed_out: boolean
  engine?: string
  trace?: NPUTrace | null
  error?: string
}

export interface ChatEntry {
  role: 'user' | 'assistant'
  content: string
  thinking?: string
  model?: string
  mode?: AIMode
  truncated?: boolean
  aborted?: boolean
  error?: string
  ts: number
}

export interface ChatSession {
  id: string
  title: string
  context_kind?: 'lesson' | 'lab' | 'source' | 'zen'
  context_key?: string
  context_label?: string
  mode?: AIMode
  updated_at: number
  messages: ChatEntry[]
}

export interface SourceLandmark {
  title: string
  start: number
  end: number
}

export interface SourceFileInfo {
  name: string
  total_lines: number
  landmarks?: SourceLandmark[]
}

export interface SourceSliceResponse {
  name: string
  start: number
  end: number
  total_lines: number
  lines: Array<{ number: number; text: string }>
  hits: number[]
}

export interface AIConfigView {
  base_url: string
  model: string
  has_key: boolean
  key_hint: string
  reasoning_effort?: ReasoningEffort
  context_window?: number
}
