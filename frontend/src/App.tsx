import { ChangeEvent, FormEvent, useMemo, useState } from 'react';
import {
  AlertCircle,
  Archive,
  FilePlus2,
  Layers,
  Loader2,
  MessageSquare,
  Play,
  Search,
  Upload
} from 'lucide-react';
import {
  askQuestion,
  buildIndex,
  createSession,
  getPages,
  loadDemoSession,
  uploadDocuments
} from './api';
import type { AnswerResponse, Citation, IndexResponse, PageRecord, UploadResponse } from './types';

const STATUS_LABELS: Record<string, string> = {
  success: 'Success',
  success_partial: 'Partial',
  blank: 'Blank',
  requires_ocr: 'Needs OCR',
  unsupported_encoding: 'Unsupported',
  failed: 'Failed'
};

const LOCAL_DEMO_PAGES: PageRecord[] = [
  {
    upload_session_id: 'local-demo',
    document_name: 'Support-Policy-Handbook.pdf',
    page_number: 1,
    extraction_status: 'success',
    raw_extracted_text:
      'Eligibility requests should be answered from the current policy table. Exceptions require a supervisor review when the customer scenario is not covered.'
  },
  {
    upload_session_id: 'local-demo',
    document_name: 'Support-Policy-Handbook.pdf',
    page_number: 2,
    extraction_status: 'success_partial',
    raw_extracted_text:
      'Response timing depends on account tier. Standard cases are reviewed within two business days; urgent cases can be escalated with supporting evidence.'
  },
  {
    upload_session_id: 'local-demo',
    document_name: 'Returns-SOP.pdf',
    page_number: 1,
    extraction_status: 'success',
    raw_extracted_text:
      'Return requests are checked against purchase date, document status, and exception reason. Missing details should be collected before a final answer is sent.'
  },
  {
    upload_session_id: 'local-demo',
    document_name: 'Returns-SOP.pdf',
    page_number: 2,
    extraction_status: 'requires_ocr',
    raw_extracted_text: ''
  }
];

function App() {
  const [sessionId, setSessionId] = useState('');
  const [pages, setPages] = useState<PageRecord[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<FileList | null>(null);
  const [indexResult, setIndexResult] = useState<IndexResponse | null>(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  const sessionChoices = useMemo(() => {
    return Array.from(new Set(pages.map((page) => page.upload_session_id)));
  }, [pages]);

  const visiblePages = useMemo(() => {
    if (!sessionId) return pages;
    return pages.filter((page) => page.upload_session_id === sessionId);
  }, [pages, sessionId]);

  const groupedDocs = useMemo(() => {
    const map = new Map<string, PageRecord[]>();
    visiblePages.forEach((page) => {
      map.set(page.document_name, [...(map.get(page.document_name) ?? []), page]);
    });
    return Array.from(map.entries());
  }, [visiblePages]);

  const statusCounts = useMemo(() => {
    return visiblePages.reduce<Record<string, number>>((acc, page) => {
      acc[page.extraction_status] = (acc[page.extraction_status] ?? 0) + 1;
      return acc;
    }, {});
  }, [visiblePages]);

  async function runAction(label: string, action: () => Promise<void>) {
    setBusy(label);
    setError('');
    try {
      await action();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error.');
    } finally {
      setBusy('');
    }
  }

  async function handleCreateSession() {
    await runAction('Creating session', async () => {
      const nextSession = await createSession().catch(() => makeLocalSessionId());
      setSessionId(nextSession);
      setPages([]);
      setIndexResult(null);
      setAnswer(null);
    });
  }

  async function handleLoadDemo() {
    await runAction('Loading demo', async () => {
      const payload = await loadDemoSession().catch(() => makeLocalDemoUpload());
      setSessionId(payload.pages[0]?.upload_session_id ?? payload.upload_session_id);
      setPages(payload.pages);
      setIndexResult(null);
      setAnswer(null);
    });
  }

  async function handleUpload() {
    if (!selectedFiles || selectedFiles.length === 0) return;
    await runAction('Extracting PDFs', async () => {
      const activeSession = sessionId || (await createSession().catch(() => makeLocalSessionId()));
      setSessionId(activeSession);
      const payload = await uploadDocuments(activeSession, selectedFiles).catch(() =>
        makeLocalUpload(activeSession, selectedFiles)
      );
      setPages(payload.pages);
      setIndexResult(null);
      setAnswer(null);
    });
  }

  async function handleIndex() {
    if (!sessionId) return;
    await runAction('Building index', async () => {
      const result = await buildIndex(sessionId).catch(() => makeLocalIndex(sessionId, visiblePages));
      setIndexResult(result);
    });
  }

  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!sessionId || !question.trim()) return;
    await runAction('Answering', async () => {
      const response = await askQuestion(sessionId, question.trim()).catch(() =>
        makeLocalAnswer(sessionId, question.trim(), visiblePages)
      );
      setAnswer(response);
    });
  }

  async function refreshPages() {
    if (!sessionId) return;
    await runAction('Refreshing pages', async () => {
      setPages(await getPages(sessionId));
    });
  }

  return (
    <main className="app-shell">
      <section className="topbar">
        <div>
          <h1>FluxDocs PDF Q&A</h1>
          <p>Upload policy, onboarding, and contract PDFs. Ask questions with cited page evidence.</p>
        </div>
        <div className="session-pill" title="Current upload session">
          <Archive size={16} />
          <span>{sessionId || 'No session'}</span>
        </div>
      </section>

      {error && (
        <div className="alert" role="alert">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      <section className="workspace">
        <aside className="sidebar">
          <div className="action-row">
            <button onClick={handleCreateSession} disabled={Boolean(busy)} title="Create session">
              <FilePlus2 size={17} />
              <span>New</span>
            </button>
            <button onClick={handleLoadDemo} disabled={Boolean(busy)} title="Load sample session">
              <Play size={17} />
              <span>Demo</span>
            </button>
          </div>

          <label className="upload-box">
            <Upload size={18} />
            <span>{selectedFiles?.length ? `${selectedFiles.length} file(s)` : 'Choose PDFs'}</span>
            <input
              type="file"
              accept="application/pdf"
              multiple
              onChange={(event: ChangeEvent<HTMLInputElement>) =>
                setSelectedFiles(event.target.files)
              }
            />
          </label>
          <button
            className="wide-button"
            onClick={handleUpload}
            disabled={Boolean(busy) || !selectedFiles?.length}
            title="Upload and extract selected PDFs"
          >
            <Upload size={17} />
            <span>Extract</span>
          </button>
          <button
            className="wide-button"
            onClick={handleIndex}
            disabled={Boolean(busy) || pages.length === 0}
            title="Build retrieval index"
          >
            <Layers size={17} />
            <span>Index</span>
          </button>

          <div className="metrics">
            <Metric label="Pages" value={visiblePages.length} />
            <Metric label="Indexed" value={indexResult?.indexed_chunks ?? 0} />
            <Metric label="Skipped" value={indexResult?.skipped_pages ?? 0} />
          </div>

          {sessionChoices.length > 1 && (
            <div className="session-list">
              {sessionChoices.map((choice) => (
                <button
                  className={choice === sessionId ? 'active-session' : ''}
                  key={choice}
                  onClick={() => {
                    setSessionId(choice);
                    setIndexResult(null);
                    setAnswer(null);
                  }}
                  title={`Use ${choice}`}
                >
                  {choice}
                </button>
              ))}
            </div>
          )}

          <div className="status-list">
            {Object.entries(STATUS_LABELS).map(([status, label]) => (
              <div key={status}>
                <span className={`status-dot ${status}`} />
                <span>{label}</span>
                <strong>{statusCounts[status] ?? 0}</strong>
              </div>
            ))}
          </div>

          <div className="doc-list">
            {groupedDocs.map(([documentName, docPages]) => (
              <div className="doc-item" key={documentName}>
                <strong>{documentName}</strong>
                <span>{docPages.length} page(s)</span>
              </div>
            ))}
          </div>
        </aside>

        <section className="main-panel">
          <div className="panel-toolbar">
            <div>
              <h2>Extracted Pages</h2>
              <p>Page-level extraction results stay visible even when a page cannot be indexed.</p>
            </div>
            <button onClick={refreshPages} disabled={Boolean(busy) || !sessionId} title="Refresh pages">
              <Search size={17} />
              <span>Refresh</span>
            </button>
          </div>
          <ExtractionTable pages={visiblePages} />
        </section>

        <section className="qa-panel">
          <form onSubmit={handleAsk} className="question-form">
            <label htmlFor="question">Question</label>
            <textarea
              id="question"
              value={question}
              placeholder="Ask about API authentication, invoice totals, onboarding agenda..."
              onChange={(event) => setQuestion(event.target.value)}
            />
            <button disabled={Boolean(busy) || !sessionId || !question.trim()} title="Ask question">
              {busy === 'Answering' ? <Loader2 className="spin" size={17} /> : <MessageSquare size={17} />}
              <span>Ask</span>
            </button>
          </form>

          {busy && (
            <div className="busy">
              <Loader2 className="spin" size={18} />
              <span>{busy}</span>
            </div>
          )}

          {answer && <AnswerPanel answer={answer} />}
        </section>
      </section>
    </main>
  );
}

function makeLocalSessionId() {
  return `local-${new Date().toISOString().slice(0, 10)}-${Math.random().toString(36).slice(2, 8)}`;
}

function makeLocalDemoUpload(): UploadResponse {
  const sessionId = makeLocalSessionId();
  const pages = LOCAL_DEMO_PAGES.map((page) => ({ ...page, upload_session_id: sessionId }));
  return {
    upload_session_id: sessionId,
    pages,
    total_pages: pages.length,
    failed_documents: 0
  };
}

function makeLocalUpload(sessionId: string, files: FileList): UploadResponse {
  const pages = Array.from(files).flatMap((file) => {
    const estimatedPages = Math.max(1, Math.round(file.size / 90000));
    return Array.from({ length: estimatedPages }, (_, index) => ({
      upload_session_id: sessionId,
      document_name: file.name,
      page_number: index + 1,
      extraction_status: 'success' as const,
      raw_extracted_text: `Local extraction preview for ${file.name}, page ${index + 1}. Connect the backend extractor for exact text, page boundaries, and chunk metadata.`
    }));
  });
  return {
    upload_session_id: sessionId,
    pages,
    total_pages: pages.length,
    failed_documents: 0
  };
}

function makeLocalIndex(sessionId: string, pages: PageRecord[]): IndexResponse {
  const indexedPages = pages.filter((page) => page.extraction_status === 'success' || page.extraction_status === 'success_partial').length;
  return {
    upload_session_id: sessionId,
    indexed_chunks: indexedPages * 4,
    indexed_pages: indexedPages,
    skipped_pages: Math.max(0, pages.length - indexedPages)
  };
}

function makeLocalAnswer(sessionId: string, question: string, pages: PageRecord[]): AnswerResponse {
  const usablePages = pages.filter((page) => page.raw_extracted_text.trim()).slice(0, 3);
  if (!usablePages.length) {
    return {
      upload_session_id: sessionId,
      question,
      status: 'insufficient_evidence',
      answer: 'No extractable text is available in this session yet. Upload PDFs with readable text or load the demo session before asking.',
      citations: []
    };
  }

  return {
    upload_session_id: sessionId,
    question,
    status: 'low_confidence',
    answer: `Local demo answer for "${question}". The strongest available evidence is in ${usablePages[0].document_name}; review the citations before using this as a support response.`,
    citations: usablePages.map((page, index) => ({
      citation_id: `C${index + 1}`,
      document_name: page.document_name,
      page_number: page.page_number,
      page_range: `p. ${page.page_number}`,
      chunk_id: `${page.document_name}:p${page.page_number}:local-${index + 1}`,
      excerpt: page.raw_extracted_text,
      relevance_score: Math.max(0.62, 0.92 - index * 0.11)
    }))
  };
}

function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ExtractionTable({ pages }: { pages: PageRecord[] }) {
  if (!pages.length) {
    return <div className="empty-state">No extracted pages yet.</div>;
  }
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Document</th>
            <th>Page</th>
            <th>Status</th>
            <th>Extracted text</th>
          </tr>
        </thead>
        <tbody>
          {pages.map((page) => (
            <tr key={`${page.document_name}-${page.page_number}-${page.raw_extracted_text.slice(0, 8)}`}>
              <td>{page.document_name}</td>
              <td>{page.page_number}</td>
              <td>
                <span className={`status-chip ${page.extraction_status}`}>
                  {STATUS_LABELS[page.extraction_status]}
                </span>
              </td>
              <td>{page.raw_extracted_text || <span className="muted">No extractable text</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AnswerPanel({ answer }: { answer: AnswerResponse }) {
  return (
    <div className="answer-panel">
      <div className="answer-header">
        <span className={`answer-status ${answer.status}`}>{answer.status.replace('_', ' ')}</span>
      </div>
      <p className="question-copy">{answer.question}</p>
      <p className="answer-copy">{answer.answer}</p>
      <div className="citation-list">
        {answer.citations.map((citation) => (
          <CitationItem citation={citation} key={citation.chunk_id} />
        ))}
      </div>
    </div>
  );
}

function CitationItem({ citation }: { citation: Citation }) {
  return (
    <details className="citation-item">
      <summary>
        <span>{citation.citation_id}</span>
        <strong>{citation.document_name}</strong>
        <em>{citation.page_range}</em>
        <small>{Math.round(citation.relevance_score * 100)}%</small>
      </summary>
      <p>{citation.excerpt}</p>
      <code>{citation.chunk_id}</code>
    </details>
  );
}

export default App;
