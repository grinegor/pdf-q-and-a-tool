export type ExtractionStatus =
  | 'success'
  | 'success_partial'
  | 'blank'
  | 'requires_ocr'
  | 'unsupported_encoding'
  | 'failed';

export type AnswerStatus = 'answered' | 'insufficient_evidence' | 'low_confidence';

export interface PageRecord {
  upload_session_id: string;
  document_name: string;
  page_number: number;
  extraction_status: ExtractionStatus;
  raw_extracted_text: string;
}

export interface UploadResponse {
  upload_session_id: string;
  pages: PageRecord[];
  total_pages: number;
  failed_documents: number;
}

export interface IndexResponse {
  upload_session_id: string;
  indexed_chunks: number;
  indexed_pages: number;
  skipped_pages: number;
}

export interface Citation {
  citation_id: string;
  document_name: string;
  page_number: number;
  page_range: string;
  chunk_id: string;
  excerpt: string;
  relevance_score: number;
}

export interface AnswerResponse {
  upload_session_id: string;
  question: string;
  status: AnswerStatus;
  answer: string;
  citations: Citation[];
}
