import { Fragment, useEffect, useRef, useState } from 'react'
import './App.css'
import type { ChatMessage, ChatResponse, CoverageResponse, ResolvedCitation, Thread, WebSource } from './types'

const MAX_CHARS = 4000
const STORAGE_KEY = 'bravo_copilot_threads_v1'

let coverageRequest: Promise<CoverageResponse> | undefined

function loadCoverage() {
  coverageRequest ??= fetch('/coverage')
    .then(async (res) => {
      if (!res.ok) throw new Error(`Coverage request failed (${res.status})`)
      return (await res.json()) as CoverageResponse
    })
    .finally(() => {
      coverageRequest = undefined
    })
  return coverageRequest
}

function newThread(): Thread {
  return { id: crypto.randomUUID(), title: 'New conversation', messages: [] }
}

function loadThreads(): Thread[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as Thread[]
      if (Array.isArray(parsed) && parsed.length > 0) return parsed
    }
  } catch {
    // ignore storage errors
  }
  return [newThread()]
}

function splitCoverageNote(text: string): { body: string; coverageNote: string | null } {
  const match = /\n\nCoverage notes?:\s*([\s\S]+)$/.exec(text)
  return match
    ? { body: text.slice(0, match.index), coverageNote: match[1] }
    : { body: text, coverageNote: null }
}

export function App() {
  const [threads, setThreads] = useState<Thread[]>(loadThreads)
  const [activeId, setActiveId] = useState<string>(() => threads[0].id)
  const [input, setInput] = useState('')
  const [pendingId, setPendingId] = useState<string | null>(null)
  const [error, setError] = useState<{ threadId: string; message: string; question: string } | null>(null)
  const messagesRef = useRef<HTMLDivElement>(null)
  const loading = pendingId !== null
  const [selectedCitation, setSelectedCitation] = useState<ResolvedCitation | null>(null)
  const [coverage, setCoverage] = useState<CoverageResponse | null>(null)
  const [coverageLoading, setCoverageLoading] = useState(true)

  useEffect(() => {
    let active = true
    loadCoverage()
      .then((data) => {
        if (active) setCoverage(data)
      })
      .catch(() => {
        if (active) {
          setCoverage({
            available: false,
            total_filings: 0,
            companies: [],
            summary: 'Database filing coverage is currently unavailable.',
          })
        }
      })
      .finally(() => {
        if (active) setCoverageLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(threads))
    } catch {
      // ignore storage errors
    }
  }, [threads])

  const activeThread = threads.find((t) => t.id === activeId) ?? threads[0]

  useEffect(() => {
    const pane = messagesRef.current
    if (pane) pane.scrollTop = pane.scrollHeight
  }, [activeThread, error, pendingId])

  function selectThread(id: string) {
    setActiveId(id)
    setSelectedCitation(null)
  }

  function createThread() {
    const t = newThread()
    setThreads((prev) => [t, ...prev])
    selectThread(t.id)
  }

  function deleteThread(id: string) {
    const remaining = threads.filter((t) => t.id !== id)
    const next = remaining.length > 0 ? remaining : [newThread()]
    setThreads(next)
    if (id === activeId) selectThread(next[0].id)
    if (error?.threadId === id) setError(null)
  }

  async function sendMessage(overrideText?: string) {
    const trimmed = (overrideText ?? input).trim()
    if (!trimmed || trimmed.length > MAX_CHARS || loading) return

    setError(null)
    if (!overrideText) {
      setInput('')
      const userMsg: ChatMessage = { id: crypto.randomUUID(), role: 'user', content: trimmed }
      setThreads((prev) =>
        prev.map((t) =>
          t.id === activeThread.id
            ? {
                ...t,
                title: t.messages.length === 0 ? trimmed.slice(0, 42) : t.title,
                messages: [...t.messages, userMsg],
              }
            : t,
        ),
      )
    }

    setPendingId(activeThread.id)
    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: trimmed, thread_id: activeThread.id }),
      })
      if (!res.ok) {
        const errBody = (await res.json().catch(() => ({}))) as { detail?: string }
        throw new Error(errBody.detail || `Request failed (${res.status})`)
      }
      const data = (await res.json()) as ChatResponse
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: data.response,
        citations: data.citations,
        webSources: data.web_sources,
        modelUsed: data.model_used,
        processingTimeMs: data.processing_time_ms,
      }
      setThreads((prev) =>
        prev.map((t) =>
          t.id === activeThread.id ? { ...t, messages: [...t.messages, assistantMsg] } : t,
        ),
      )
      setSelectedCitation(data.citations[0] ?? null)
    } catch (err) {
      setError({
        threadId: activeThread.id,
        question: trimmed,
        message: err instanceof Error ? err.message : 'Unable to reach copilot',
      })
    } finally {
      setPendingId(null)
    }
  }

  function renderCitedText(text: string, citations: ResolvedCitation[] = [], sources: WebSource[] = []) {
    const byLabel = new Map<string, ResolvedCitation>()
    for (const c of citations) {
      if (!byLabel.has(c.citation_label)) byLabel.set(c.citation_label, c)
    }
    const parts = text.split(/(\[(?:SEC )?\d+\])/g)
    return parts.map((part, idx) => {
      const source = part.startsWith('[SEC ') ? sources[Number(part.slice(5, -1)) - 1] : null
      if (source) {
        return (
          <a key={idx} className="cite-pill" href={source.url} title={source.title}
            target="_blank" rel="noopener noreferrer">{part}</a>
        )
      }
      const match = byLabel.get(part)
      if (!match) return <Fragment key={idx}>{part}</Fragment>
      const isActive = selectedCitation?.citation_label === match.citation_label &&
        selectedCitation?.passage_id === match.passage_id
      return (
        <button
          key={idx}
          type="button"
          className={`cite-pill ${isActive ? 'active' : ''}`}
          onClick={() => setSelectedCitation(match)}
          title={`${match.source.company} ${match.source.form_type} FY${match.source.fiscal_year} p.${match.pdf_page}`}
        >
          {part}
        </button>
      )
    })
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">Bravo Document Copilot</div>
        <button type="button" className="new-chat-btn" onClick={createThread}>
          + New Chat
        </button>
        <div className="thread-list">
          {threads.map((t) => (
            <div key={t.id} className={`thread-item ${t.id === activeThread.id ? 'active' : ''}`}>
              <button type="button" className="thread-select" onClick={() => selectThread(t.id)}>
                {t.title}
              </button>
              <button
                type="button"
                className="thread-delete"
                aria-label="Delete conversation"
                onClick={() => deleteThread(t.id)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
        <div className="coverage-panel">
          <div className="coverage-title">
            <span>Database Coverage</span>
            {coverage?.available && <span>{coverage.total_filings}</span>}
          </div>
          {coverageLoading ? (
            <div className="coverage-muted">Checking indexed filings…</div>
          ) : coverage && coverage.companies.length > 0 ? (
            <div className="coverage-list">
              {coverage.companies.map((c) => (
                <div key={c.company} className="coverage-row">
                  <strong>
                    {c.company} ({c.ticker})
                  </strong>
                  <span>{c.filings.join(', ')}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="coverage-muted">
              {coverage?.summary ?? 'No published filings indexed.'}
            </div>
          )}
        </div>
      </aside>

      <main className="chat-pane">
        <div className="messages" ref={messagesRef}>
          {activeThread.messages.length === 0 && (
            <div className="empty-state">
              <h2>SEC Filing Research Copilot</h2>
              <p>Ask about filings, compare annual results or project the next fiscal year.</p>
              <div className="coverage-card">
                <div className="coverage-card-title">Available in Database</div>
                {coverageLoading ? (
                  <p className="coverage-card-note">Checking indexed filings…</p>
                ) : coverage && coverage.companies.length > 0 ? (
                  <ul className="coverage-card-list">
                    {coverage.companies.map((c) => (
                      <li key={c.company}>
                        <strong>
                          {c.company} ({c.ticker})
                        </strong>
                        : {c.filings.join(', ')}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="coverage-card-note">
                    {coverage?.summary ?? 'No published filings indexed.'}
                  </p>
                )}
              </div>
            </div>
          )}

          {activeThread.messages.map((msg) => {
            const { body, coverageNote } =
              msg.role === 'assistant'
                ? splitCoverageNote(msg.content)
                : { body: msg.content, coverageNote: null }

            return (
              <div key={msg.id} className={`message ${msg.role}`}>
                <div className="msg-role">{msg.role === 'user' ? 'Analyst' : 'Copilot'}</div>
                <div className="msg-body">{renderCitedText(body, msg.citations, msg.webSources)}</div>
                {coverageNote && <div className="coverage-banner">Coverage: {coverageNote}</div>}
                {msg.citations && msg.citations.length > 0 && (
                  <div className="cite-bar">
                    {msg.citations.map((c, i) => (
                      <button
                        key={`${c.passage_id}-${i}`}
                        type="button"
                        className="cite-chip"
                        onClick={() => setSelectedCitation(c)}
                      >
                        {c.citation_label} {c.source.company} {c.source.form_type} FY
                        {c.source.fiscal_year} · p.{c.pdf_page}
                      </button>
                    ))}
                  </div>
                )}
                {msg.webSources?.map((source, i) => (
                  <div className="cite-bar" key={`${source.url}-${i}`}>
                    <a className="cite-chip" href={source.url} target="_blank" rel="noopener noreferrer">
                      [SEC {i + 1}] {source.title} ↗
                    </a>
                  </div>
                ))}
                {msg.modelUsed && (
                  <div className="msg-meta">
                    {msg.modelUsed} · {msg.processingTimeMs}ms
                  </div>
                )}
              </div>
            )
          })}

          {pendingId === activeId && <div className="status-note">Searching filings and verifying citations…</div>}
          {error?.threadId === activeId && (
            <div className="error-banner" role="alert">
              <span>{error.message}</span>
              <button type="button" disabled={loading} onClick={() => void sendMessage(error.question)}>
                Retry
              </button>
            </div>
          )}
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault()
            void sendMessage()
          }}
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            maxLength={MAX_CHARS}
            rows={3}
            placeholder="Ask about Apple, Microsoft, or any indexed 10-K/10-Q..."
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void sendMessage()
              }
            }}
          />
          <div className="composer-footer">
            <span className={input.length > MAX_CHARS ? 'over-limit' : 'char-count'}>
              {input.length} / {MAX_CHARS}
            </span>
            <button type="submit" disabled={loading || !input.trim() || input.length > MAX_CHARS}>
              {loading ? 'Sending…' : 'Send'}
            </button>
          </div>
        </form>
      </main>

      {selectedCitation && activeThread.messages.some((m) => m.citations?.includes(selectedCitation)) && (
        <aside className="evidence-pane">
          <div className="evidence-header">
            <strong>Source Evidence</strong>
            <button type="button" onClick={() => setSelectedCitation(null)}>
              ×
            </button>
          </div>
          <div className="evidence-meta">
            <div>
              <strong>
                {selectedCitation.source.company} · {selectedCitation.source.form_type} · FY
                {selectedCitation.source.fiscal_year}
              </strong>
            </div>
            <div>
              PDF Page <strong>{selectedCitation.pdf_page}</strong>
              {selectedCitation.printed_page_label
                ? ` (Printed p. ${selectedCitation.printed_page_label})`
                : ''}
            </div>
          </div>
          <div className="evidence-label">Verbatim Excerpt {selectedCitation.citation_label}</div>
          <blockquote className="evidence-excerpt">{selectedCitation.excerpt}</blockquote>
        </aside>
      )}
    </div>
  )
}

export default App
