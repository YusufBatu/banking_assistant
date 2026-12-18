export interface ApiErrorPayload {
  error: string;
  message: string;
  details?: unknown;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
}

export interface Source {
  document_id: string;
  filename: string;
  page: number;
  effective_date: string | null;
  source_updated_date: string | null;
}

export interface FeeFields {
  fee: string | null;
  currency: string | null;
  minimum_fee: string | null;
  maximum_fee: string | null;
  percentage_fee: string | null;
  minimum_percentage_fee: string | null;
  maximum_percentage_fee: string | null;
  conditions: string | null;
}

export interface FeeAnswer extends FeeFields {
  status: "answered" | "not_found" | "needs_clarification";
  answer: string;
  bank: string | null;
  category: string | null;
  channel: string | null;
  description: string | null;
  sources: Source[];
  duration_ms: number;
}

export interface SearchRecord extends FeeFields {
  bank: string;
  category: string | null;
  transaction_type: string | null;
  channel: string | null;
  description: string;
  source: Source;
}

export interface SearchResultItem {
  rank: number;
  record_id: string;
  score: number;
  reranker_score: number | null;
  record: SearchRecord;
}

export interface SearchResponse {
  query: string;
  results: SearchResultItem[];
  duration_ms: number;
}

export interface BankFeeEvidence extends FeeFields {
  bank: string;
  status: "found" | "not_found" | "ambiguous";
  category: string | null;
  channel: string | null;
  transaction_type: string | null;
  description: string | null;
  effective_date: string | null;
  source_updated_date: string | null;
  source: Source | null;
  reason: string | null;
}

export interface PairwiseFeeDifference {
  first_bank: string;
  second_bank: string;
  status: "comparable" | "not_comparable";
  currency: string | null;
  fee_difference: string | null;
  minimum_fee_difference: string | null;
  maximum_fee_difference: string | null;
  percentage_fee_difference: string | null;
  minimum_percentage_fee_difference: string | null;
  maximum_percentage_fee_difference: string | null;
  reason: string | null;
}

export interface CompareResponse {
  status:
    | "comparable"
    | "partially_comparable"
    | "not_comparable"
    | "not_found";
  query: string;
  category: string;
  channel: string | null;
  banks: BankFeeEvidence[];
  comparisons: PairwiseFeeDifference[];
  message: string;
  duration_ms: number;
}

interface BanksResponse {
  banks: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function formatDetails(details: unknown): string | undefined {
  if (typeof details === "string") {
    return details;
  }
  if (!Array.isArray(details)) {
    return undefined;
  }

  const messages = details.flatMap((item) => {
    if (!isRecord(item)) {
      return [];
    }
    const message = typeof item.msg === "string" ? item.msg : undefined;
    const location = Array.isArray(item.loc)
      ? item.loc.filter((part): part is string | number => {
          return typeof part === "string" || typeof part === "number";
        })
      : [];
    if (!message) {
      return [];
    }
    return [location.length ? `${location.join(".")}: ${message}` : message];
  });

  return messages.length ? messages.join("; ") : undefined;
}

async function requestJson<T>(
  path: string,
  payload?: Record<string, unknown>,
): Promise<T> {
  const response = await fetch(path, {
    method: payload ? "POST" : "GET",
    headers: payload ? { "Content-Type": "application/json" } : undefined,
    body: payload ? JSON.stringify(payload) : undefined,
  });

  let body: unknown;
  try {
    body = await response.json();
  } catch {
    throw new Error(
      `Sunucu geçerli JSON yanıtı vermedi (HTTP ${response.status}).`,
    );
  }

  if (!response.ok) {
    const apiError = isRecord(body) ? body : undefined;
    const message =
      typeof apiError?.message === "string"
        ? apiError.message
        : `İstek başarısız oldu (HTTP ${response.status}).`;
    const details = formatDetails(apiError?.details);
    throw new Error(details ? `${message} ${details}` : message);
  }

  return body as T;
}

export async function fetchHealth() {
  return requestJson<HealthResponse>("/health");
}

export async function fetchBanks() {
  const response = await requestJson<BanksResponse>("/banks");
  if (!Array.isArray(response.banks)) {
    throw new Error("Sunucu geçerli bir banka listesi döndürmedi.");
  }
  return response.banks;
}

export function askFee(payload: Record<string, unknown>) {
  return requestJson<FeeAnswer>("/ask", payload);
}

export function searchFees(payload: Record<string, unknown>) {
  return requestJson<SearchResponse>("/search", payload);
}

export function compareFees(payload: Record<string, unknown>) {
  return requestJson<CompareResponse>("/compare", payload);
}
