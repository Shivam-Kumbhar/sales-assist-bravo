export interface CitationSource {
  company: string
  form_type: string
  fiscal_year: number
}

export interface ResolvedCitation {
  passage_id: string
  document_id: string
  document_version: string
  pdf_page: number
  printed_page_label: string | null
  citation_label: string
  excerpt: string
  citation_id: string | null
  source: CitationSource
}

export interface ChatResponse {
  web_sources: WebSource[]
  citations: ResolvedCitation[]
  response: string
  thread_id: string
  model_used: string
  cached: boolean
  processing_time_ms: number
  timestamp: string
}

export interface WebSource {
  title: string
  url: string
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: ResolvedCitation[]
  webSources?: WebSource[]
  modelUsed?: string
  processingTimeMs?: number
}

export interface Thread {
  id: string
  title: string
  messages: ChatMessage[]
}

export interface CompanyCoverage {
  company: string
  ticker: string
  years: number[]
  forms: string[]
  filings: string[]
}

export interface CoverageResponse {
  available: boolean
  total_filings: number
  companies: CompanyCoverage[]
  summary: string
}
