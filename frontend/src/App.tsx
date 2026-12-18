import {
  useEffect,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  ArrowLeftRight,
  ArrowRight,
  BadgeCheck,
  Building2,
  CalendarDays,
  Check,
  CircleAlert,
  Clock3,
  FileText,
  Landmark,
  LoaderCircle,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  WalletCards,
} from "lucide-react";
import {
  askFee,
  compareFees,
  fetchBanks,
  fetchHealth,
  searchFees,
  type BankFeeEvidence,
  type CompareResponse,
  type FeeAnswer,
  type FeeFields,
  type HealthResponse,
  type SearchResponse,
  type Source,
} from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input, Textarea } from "@/components/ui/input";

const categories = [
  { value: "EFT", label: "EFT" },
  { value: "FAST", label: "FAST" },
  { value: "Havale", label: "Havale" },
  { value: "Credit Card", label: "Kredi kartı" },
  { value: "Cash Withdrawal", label: "Nakit çekim" },
  { value: "Account", label: "Hesap" },
];

const channels = [
  { value: "Mobile", label: "Mobil" },
  { value: "Internet", label: "İnternet" },
  { value: "Branch", label: "Şube" },
  { value: "ATM", label: "ATM" },
];

const currencies = [
  { value: "TRY", label: "TRY — Türk lirası" },
  { value: "USD", label: "USD — Amerikan doları" },
  { value: "EUR", label: "EUR — Avro" },
];

type ViewMode = "ask" | "compare";

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Beklenmeyen bir hata oluştu.";
}

const integerFormatter = new Intl.NumberFormat("tr-TR", {
  maximumFractionDigits: 0,
});

function formatNumber(value: string | number) {
  const raw = String(value);
  const match = /^(-?)(\d+)(?:\.(\d+))?$/.exec(raw);
  if (!match) {
    return raw;
  }

  const [, sign, integer, fraction] = match;
  const groupedInteger = integerFormatter.format(BigInt(integer));
  const formattedInteger = sign === "-" ? `-${groupedInteger}` : groupedInteger;
  return fraction ? `${formattedInteger},${fraction}` : formattedInteger;
}

function formatMoney(value: string | null, currency: string | null) {
  if (value === null) {
    return null;
  }
  const amount = formatNumber(value);
  return currency ? `${amount} ${currency === "TRY" ? "TL" : currency}` : amount;
}

function formatPercent(value: string | null) {
  return value === null ? null : `%${formatNumber(value)}`;
}

function formatDuration(value: number) {
  return `${new Intl.NumberFormat("tr-TR", {
    maximumFractionDigits: 0,
  }).format(value)} ms`;
}

function dateLabel(value: string | null | undefined) {
  if (!value) {
    return "Belirtilmemiş";
  }
  const parsed = new Date(`${value}T00:00:00`);
  return Number.isNaN(parsed.getTime())
    ? value
    : new Intl.DateTimeFormat("tr-TR", { dateStyle: "medium" }).format(parsed);
}

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint ? <span className="field-hint">{hint}</span> : null}
    </label>
  );
}

function SourceCard({ source }: { source: Source }) {
  return (
    <div className="source-card">
      <div className="source-icon">
        <FileText size={17} aria-hidden="true" />
      </div>
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-semibold text-slate-800">
          {source.filename}
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Sayfa {source.page} · Yürürlük: {dateLabel(source.effective_date)}
        </p>
      </div>
      <Badge variant="outline">Kaynak</Badge>
    </div>
  );
}

function FeeBreakdown({
  values,
}: {
  values: FeeFields;
}) {
  const rows = [
    ["Sabit ücret", formatMoney(values.fee, values.currency)],
    ["Asgari ücret", formatMoney(values.minimum_fee, values.currency)],
    ["Azami ücret", formatMoney(values.maximum_fee, values.currency)],
    ["Ücret oranı", formatPercent(values.percentage_fee)],
    ["Asgari oran", formatPercent(values.minimum_percentage_fee)],
    ["Azami oran", formatPercent(values.maximum_percentage_fee)],
  ].filter((item): item is [string, string] => item[1] !== null);

  if (!rows.length && !values.conditions) {
    return null;
  }

  return (
    <div className="mt-5">
      {rows.length ? (
        <dl className="grid gap-3 sm:grid-cols-2">
          {rows.map(([label, value]) => (
            <div key={label} className="fee-cell">
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      {values.conditions ? (
        <div className="conditions">
          <span className="font-semibold">Koşullar</span>
          <p>{values.conditions}</p>
        </div>
      ) : null}
    </div>
  );
}

function SearchOutcome({
  answer,
  results,
}: {
  answer: FeeAnswer;
  results: SearchResponse;
}) {
  const isAnswered = answer.status === "answered";
  const needsClarification = answer.status === "needs_clarification";
  return (
    <section className="space-y-5" aria-live="polite">
      <Card className="overflow-hidden">
        <div className={isAnswered ? "answer-accent answer-accent-success" : "answer-accent answer-accent-muted"} />
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {isAnswered ? (
                <BadgeCheck className="text-teal-700" size={20} aria-hidden="true" />
              ) : (
                <CircleAlert className="text-amber-600" size={20} aria-hidden="true" />
              )}
              <CardTitle>
                {isAnswered
                  ? "Tarifede bulunan bilgi"
                  : needsClarification
                    ? "Ek bilgi gerekiyor"
                    : "Doğrulanmış kayıt bulunamadı"}
              </CardTitle>
            </div>
            <Badge variant={isAnswered ? "success" : "warning"}>
              {isAnswered
                ? "Kaynakla doğrulandı"
                : needsClarification
                  ? "Bilgi gerekli"
                  : "Tarifede bulunamadı"}
            </Badge>
          </div>
          <CardDescription>
            {answer.bank ?? "Banka belirtilmedi"}
            {answer.category ? ` · ${answer.category}` : ""}
            {answer.channel ? ` · ${answer.channel}` : ""}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <p className={isAnswered ? "answer-copy" : "not-found-copy"}>
            {answer.answer}
          </p>
          {isAnswered ? <FeeBreakdown values={answer} /> : null}
          <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-slate-100 pt-4 text-xs text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <Clock3 size={14} aria-hidden="true" />
              Cevap {formatDuration(answer.duration_ms)}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Search size={14} aria-hidden="true" />
              Arama {formatDuration(results.duration_ms)}
            </span>
          </div>
          {answer.sources.length ? (
            <div className="mt-4 space-y-2">
              {answer.sources.map((source) => (
                <SourceCard key={`${source.document_id}-${source.page}`} source={source} />
              ))}
            </div>
          ) : null}
        </CardContent>
      </Card>

      <div className="flex items-center justify-between gap-3 px-1">
        <div>
          <h3 className="text-sm font-bold text-slate-800">Arama sonuçları</h3>
          <p className="mt-1 text-xs text-slate-500">
            {results.results.length} ilgili tarife kaydı
          </p>
        </div>
        <Badge variant="outline">İlk {results.results.length} sonuç</Badge>
      </div>
      {results.results.length ? (
        <div className="space-y-3">
          {results.results.map((item) => (
            <Card key={item.record_id} className="candidate-card">
              <CardContent className="p-5">
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge variant="outline">#{item.rank}</Badge>
                      <span className="text-sm font-bold text-slate-800">
                        {item.record.bank}
                      </span>
                      {item.record.category ? (
                        <Badge variant="secondary">{item.record.category}</Badge>
                      ) : null}
                      {item.record.transaction_type ? (
                        <Badge variant="outline">{item.record.transaction_type}</Badge>
                      ) : null}
                      {item.record.channel ? (
                        <Badge variant="secondary">{item.record.channel}</Badge>
                      ) : null}
                    </div>
                    <p className="mt-3 text-sm leading-6 text-slate-600">
                      {item.record.description}
                    </p>
                  </div>
                  {formatMoney(item.record.fee, item.record.currency) ? (
                    <p className="whitespace-nowrap text-lg font-bold text-navy-900">
                      {formatMoney(item.record.fee, item.record.currency)}
                    </p>
                  ) : null}
                </div>
                <FeeBreakdown values={item.record} />
                <div className="mt-4 border-t border-slate-100 pt-3">
                  <SourceCard source={item.record.source} />
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      ) : (
        <Card>
          <CardContent className="py-8 text-center text-sm text-slate-500">
            Bu sorgu için arama sonucu dönmedi.
          </CardContent>
        </Card>
      )}
    </section>
  );
}

function ComparisonOutcome({ result }: { result: CompareResponse }) {
  const statusLabel: Record<CompareResponse["status"], string> = {
    comparable: "Karşılaştırılabilir",
    partially_comparable: "Kısmen karşılaştırılabilir",
    not_comparable: "Ücretler eşleştirilemedi",
    not_found: "Kayıt bulunamadı",
  };
  const statusVariant =
    result.status === "comparable"
      ? "success"
      : result.status === "not_found" || result.status === "not_comparable"
        ? "warning"
        : "secondary";

  return (
    <section className="space-y-5" aria-live="polite">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <CardTitle>Banka karşılaştırması</CardTitle>
              <CardDescription className="mt-2">
                {result.message}
              </CardDescription>
            </div>
            <Badge variant={statusVariant}>{statusLabel[result.status]}</Badge>
          </div>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 md:grid-cols-2">
            {result.banks.map((bank) => (
              <BankEvidence key={bank.bank} bank={bank} />
            ))}
          </div>
          {result.comparisons.length ? (
            <div className="mt-6">
              <div className="mb-3 flex items-center gap-2 text-sm font-bold text-slate-800">
                <ArrowLeftRight size={16} aria-hidden="true" />
                Doğrulanabilir farklar
              </div>
              <div className="space-y-3">
                {result.comparisons.map((comparison) => (
                  <div
                    className="comparison-row"
                    key={`${comparison.first_bank}-${comparison.second_bank}`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <p className="text-sm font-semibold text-slate-800">
                        {comparison.first_bank}
                        <ArrowRight className="mx-2 inline text-slate-400" size={14} aria-hidden="true" />
                        {comparison.second_bank}
                      </p>
                      <Badge
                        variant={
                          comparison.status === "comparable" ? "success" : "warning"
                        }
                      >
                        {comparison.status === "comparable"
                          ? "Aynı koşullarda"
                          : "Karşılaştırılamaz"}
                      </Badge>
                    </div>
                    {comparison.status === "comparable" ? (
                      <div className="mt-3 grid gap-2 sm:grid-cols-3">
                        {[
                            ["Ücret farkı", comparison.fee_difference, "amount"],
                            ["Asgari fark", comparison.minimum_fee_difference, "amount"],
                            ["Azami fark", comparison.maximum_fee_difference, "amount"],
                            ["Oran farkı", comparison.percentage_fee_difference, "percent"],
                            ["Asgari oran farkı", comparison.minimum_percentage_fee_difference, "percent"],
                            ["Azami oran farkı", comparison.maximum_percentage_fee_difference, "percent"],
                          ]
                          .filter(
                              (item): item is [string, string, string] => item[1] !== null,
                          )
                            .map(([label, value, kind]) => (
                            <div className="fee-cell" key={label}>
                              <span>{label}</span>
                              <strong>
                                  {kind === "percent" ? "%" : ""}
                                  {formatNumber(value)}
                                  {kind === "amount"
                                    ? ` ${comparison.currency === "TRY" ? "TL" : comparison.currency ?? ""}`
                                    : ""}
                              </strong>
                            </div>
                          ))}
                      </div>
                    ) : (
                      <p className="mt-2 text-sm text-slate-500">
                        {comparison.reason ?? "Bu ücret çifti doğrulanamadı."}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </CardContent>
      </Card>
      <p className="flex items-center gap-2 px-1 text-xs text-slate-500">
        <Clock3 size={14} aria-hidden="true" />
        Arama ve karşılaştırma {formatDuration(result.duration_ms)}
      </p>
    </section>
  );
}

function BankEvidence({ bank }: { bank: BankFeeEvidence }) {
  const found = bank.status === "found";
  return (
    <div className="bank-evidence">
      <div className="flex items-center justify-between gap-2">
        <h3 className="font-semibold text-slate-800">{bank.bank}</h3>
        <Badge variant={found ? "success" : "warning"}>
          {found
            ? "Kayıt bulundu"
            : bank.status === "ambiguous"
              ? "Belirsiz"
              : "Bulunamadı"}
        </Badge>
      </div>
      {found ? (
        <>
          {bank.description ? (
            <p className="mt-3 text-sm leading-5 text-slate-600">
              {bank.description}
            </p>
          ) : null}
          <FeeBreakdown values={bank} />
          {bank.source ? (
            <div className="mt-4">
              <SourceCard source={bank.source} />
            </div>
          ) : null}
        </>
      ) : (
        <p className="mt-3 text-sm leading-5 text-slate-500">
          {bank.reason ?? "Doğrulanabilir ücret bilgisi bulunamadı."}
        </p>
      )}
    </div>
  );
}

function App() {
  const [mode, setMode] = useState<ViewMode>("ask");
  const [banks, setBanks] = useState<string[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const [metadataLoading, setMetadataLoading] = useState(true);
  const [metadataAttempt, setMetadataAttempt] = useState(0);

  const [query, setQuery] = useState("");
  const [bank, setBank] = useState("");
  const [category, setCategory] = useState("");
  const [channel, setChannel] = useState("");
  const [currency, setCurrency] = useState("");
  const [effectiveDate, setEffectiveDate] = useState("");
  const [answer, setAnswer] = useState<FeeAnswer | null>(null);
  const [searchResults, setSearchResults] = useState<SearchResponse | null>(null);

  const [compareQuery, setCompareQuery] = useState("");
  const [compareBanks, setCompareBanks] = useState<string[]>([]);
  const [compareCategory, setCompareCategory] = useState("EFT");
  const [compareChannel, setCompareChannel] = useState("");
  const [compareCurrency, setCompareCurrency] = useState("");
  const [compareDate, setCompareDate] = useState("");
  const [comparison, setComparison] = useState<CompareResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [requestError, setRequestError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setMetadataLoading(true);
    setMetadataError(null);
    Promise.all([fetchBanks(), fetchHealth()])
      .then(([bankList, healthResult]) => {
        if (active) {
          setBanks(bankList);
          setHealth(healthResult);
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setMetadataError(errorMessage(error));
          setHealth(null);
        }
      })
      .finally(() => {
        if (active) {
          setMetadataLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [metadataAttempt]);

  useEffect(() => {
    if (banks.length < 2) {
      return;
    }
    setCompareBanks((selected) => {
      const valid = selected.filter((item) => banks.includes(item));
      return valid.length >= 2 ? valid : banks.slice(0, 2);
    });
  }, [banks]);

  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setRequestError(null);
    setAnswer(null);
    setSearchResults(null);

    const payload = {
      query: query.trim(),
      ...(bank ? { bank } : {}),
      ...(category ? { category } : {}),
      ...(channel ? { channel } : {}),
      ...(currency ? { currency } : {}),
      ...(effectiveDate ? { effective_date: effectiveDate } : {}),
    };

    try {
      const [answerResult, searchResult] = await Promise.all([
        askFee(payload),
        searchFees({
          query: query.trim(),
          ...(bank ? { bank } : {}),
          ...(category ? { category } : {}),
          ...(channel ? { channel } : {}),
          ...(effectiveDate ? { effective_date: effectiveDate } : {}),
          limit: bank ? 5 : 50,
        }),
      ]);
      const resultBank = bank || answerResult.bank;
      setAnswer(answerResult);
      setSearchResults({
        ...searchResult,
        results: searchResult.results
          .filter(
            (item) =>
              (!resultBank || item.record.bank === resultBank) &&
              (!currency || item.record.currency === currency),
          )
          .slice(0, 5)
          .map((item, index) => ({ ...item, rank: index + 1 })),
      });
    } catch (error) {
      setRequestError(errorMessage(error));
    } finally {
      setLoading(false);
    }
  }

  async function handleCompare(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setRequestError(null);
    setComparison(null);

    try {
      const result = await compareFees({
        query: compareQuery.trim(),
        banks: compareBanks,
        category: compareCategory,
        ...(compareChannel ? { channel: compareChannel } : {}),
        ...(compareCurrency ? { currency: compareCurrency } : {}),
        ...(compareDate ? { effective_date: compareDate } : {}),
      });
      setComparison(result);
    } catch (error) {
      setRequestError(errorMessage(error));
    } finally {
      setLoading(false);
    }
  }

  function toggleCompareBank(value: string) {
    setCompareBanks((selected) => {
      if (selected.includes(value)) {
        return selected.filter((item) => item !== value);
      }
      if (selected.length >= 10) {
        return selected;
      }
      return [...selected, value];
    });
  }

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="app-header">
        <div className="container flex h-[76px] items-center justify-between">
          <a className="brand-lockup" href="/" aria-label="Banka Ücret Asistanı ana sayfa">
            <span className="brand-mark">
              <Landmark size={21} strokeWidth={2.2} aria-hidden="true" />
            </span>
            <span>
              <span className="brand-name">ücret<span>pusula</span></span>
              <span className="brand-caption">BANKACILIK TARİFELERİ</span>
            </span>
          </a>
          <div className="flex items-center gap-3">
            <span className="hidden text-xs font-medium text-slate-500 sm:inline">
              Yerel ve kaynak dayanaklı
            </span>
            <div className="connection-pill" role="status">
              <span
                className={
                  metadataLoading
                    ? "connection-dot connection-dot-loading"
                    : health
                      ? "connection-dot"
                      : "connection-dot connection-dot-offline"
                }
              />
              {metadataLoading
                ? "Bağlanıyor"
                : health
                  ? "API bağlantısı hazır"
                  : "API bağlantısı yok"}
            </div>
          </div>
        </div>
      </header>

      <main className="container pb-16 pt-8 md:pt-12">
        <section className="hero-panel">
          <div className="hero-orbit hero-orbit-one" />
          <div className="hero-orbit hero-orbit-two" />
          <div className="hero-content">
            <div className="hero-eyebrow">
              <ShieldCheck size={15} aria-hidden="true" />
              TARİFEYE DAYALI · KAYNAĞI GÖSTERİLEN
            </div>
            <h1>
              Banka ücretlerinde
              <br className="hidden sm:block" />{" "}
              <span>net cevaplar.</span>
            </h1>
            <p>
              Tarifeleri sorun, bankaları karşılaştırın. Her yanıt, dayandığı
              belge ve sayfayla birlikte.
            </p>
            <div className="hero-footnote">
              <BadgeCheck size={15} aria-hidden="true" />
              Tutarlar yalnızca doğrulanmış tarife kayıtlarından gelir.
            </div>
          </div>
          <div className="hero-stat" aria-hidden="true">
            <span className="hero-stat-icon">
              <WalletCards size={21} />
            </span>
            <span className="hero-stat-label">Kaynağı belli</span>
            <span className="hero-stat-title">Her ücret.</span>
            <span className="hero-stat-title hero-stat-title-accent">Her seferinde.</span>
            <span className="hero-stat-rule" />
            <span className="hero-stat-meta">BELGE · SAYFA · TARİFE</span>
          </div>
        </section>

        <div className="workspace-grid">
          <div className="workspace-main">
            <div className="mode-tabs" role="group" aria-label="İşlem türü">
              <button
                type="button"
                className={mode === "ask" ? "mode-tab mode-tab-active" : "mode-tab"}
                aria-pressed={mode === "ask"}
                disabled={loading}
                onClick={() => {
                  setMode("ask");
                  setRequestError(null);
                  setComparison(null);
                }}
              >
                <Search size={17} aria-hidden="true" />
                Ücret sorgula
              </button>
              <button
                type="button"
                className={mode === "compare" ? "mode-tab mode-tab-active" : "mode-tab"}
                aria-pressed={mode === "compare"}
                disabled={loading}
                onClick={() => {
                  setMode("compare");
                  setRequestError(null);
                  setAnswer(null);
                  setSearchResults(null);
                }}
              >
                <ArrowLeftRight size={17} aria-hidden="true" />
                Bankaları karşılaştır
              </button>
            </div>

            <Card className="form-card">
              {mode === "ask" ? (
                <>
                  <CardHeader className="pb-2">
                    <div className="flex items-start gap-3">
                      <span className="section-icon">
                        <Search size={18} aria-hidden="true" />
                      </span>
                      <div>
                        <CardTitle>Ne öğrenmek istiyorsunuz?</CardTitle>
                        <CardDescription className="mt-2">
                          Sorunuzu yazın; filtreleri isteğe bağlı olarak daraltın.
                        </CardDescription>
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent>
                    <form className="space-y-5" onSubmit={handleAsk}>
                      <Field
                        label="Sorunuz"
                        hint="Örnek: Akbank mobil EFT ücreti ne kadar?"
                      >
                        <Textarea
                          required
                          maxLength={2000}
                          value={query}
                          onChange={(event) => setQuery(event.target.value)}
                          placeholder="Örn. Akbank mobil EFT ücreti ne kadar?"
                          aria-label="Ücret sorgusu"
                        />
                      </Field>

                      <div className="form-divider">
                        <SlidersHorizontal size={15} aria-hidden="true" />
                        İSTEĞE BAĞLI FİLTRELER
                      </div>
                      <div className="grid gap-4 sm:grid-cols-2">
                        <Field label="Banka">
                          <select
                            className="select-control"
                            value={bank}
                            onChange={(event) => setBank(event.target.value)}
                          >
                            <option value="">Tüm bankalar</option>
                            {banks.map((item) => (
                              <option key={item} value={item}>{item}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="İşlem kategorisi">
                          <select
                            className="select-control"
                            value={category}
                            onChange={(event) => setCategory(event.target.value)}
                          >
                            <option value="">Otomatik algıla</option>
                            {categories.map((item) => (
                              <option key={item.value} value={item.value}>{item.label}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="İşlem kanalı">
                          <select
                            className="select-control"
                            value={channel}
                            onChange={(event) => setChannel(event.target.value)}
                          >
                            <option value="">Tüm kanallar</option>
                            {channels.map((item) => (
                              <option key={item.value} value={item.value}>{item.label}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="Para birimi">
                          <select
                            className="select-control"
                            value={currency}
                            onChange={(event) => setCurrency(event.target.value)}
                          >
                            <option value="">Fark etmez</option>
                            {currencies.map((item) => (
                              <option key={item.value} value={item.value}>{item.label}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="Tarife yürürlük tarihi">
                          <div className="input-with-icon">
                            <CalendarDays size={16} aria-hidden="true" />
                            <Input
                              className="input-with-icon-control"
                              type="date"
                              value={effectiveDate}
                              onChange={(event) => setEffectiveDate(event.target.value)}
                              aria-label="Tarife yürürlük tarihi"
                            />
                          </div>
                        </Field>
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                        <p className="flex items-center gap-2 text-xs text-slate-500">
                          <ShieldCheck size={15} className="text-teal-700" aria-hidden="true" />
                          Bilgi bulunamazsa sistem tahmin yürütmez.
                        </p>
                        <Button
                          type="submit"
                          size="lg"
                          disabled={loading || metadataLoading || Boolean(metadataError)}
                        >
                          {loading ? (
                            <LoaderCircle className="animate-spin" size={17} aria-hidden="true" />
                          ) : (
                            <Search size={17} aria-hidden="true" />
                          )}
                          {loading ? "Tarifeler taranıyor" : "Ücreti bul"}
                          {!loading ? <ArrowRight size={16} aria-hidden="true" /> : null}
                        </Button>
                      </div>
                    </form>
                  </CardContent>
                </>
              ) : (
                <>
                  <CardHeader className="pb-2">
                    <div className="flex items-start gap-3">
                      <span className="section-icon">
                        <ArrowLeftRight size={18} aria-hidden="true" />
                      </span>
                      <div>
                        <CardTitle>Ücretleri aynı ölçütte kıyaslayın</CardTitle>
                        <CardDescription className="mt-2">
                          Karşılaştırma yalnızca uyumlu işlem, koşul ve tarife tarihleri için yapılır.
                        </CardDescription>
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent>
                    <form className="space-y-5" onSubmit={handleCompare}>
                      <Field label="İşlem veya soru">
                        <Input
                          required
                          maxLength={2000}
                          value={compareQuery}
                          onChange={(event) => setCompareQuery(event.target.value)}
                          placeholder="Örn. Mobil kanaldan yapılan EFT"
                        />
                      </Field>
                      <fieldset className="space-y-2">
                        <legend className="field-label">Karşılaştırılacak bankalar</legend>
                        <div className="flex flex-wrap gap-2">
                          {banks.map((item) => {
                            const selected = compareBanks.includes(item);
                            return (
                              <button
                                type="button"
                                key={item}
                                aria-pressed={selected}
                                onClick={() => toggleCompareBank(item)}
                                className={selected ? "bank-chip bank-chip-selected" : "bank-chip"}
                              >
                                {selected ? <Check size={14} aria-hidden="true" /> : <Building2 size={14} aria-hidden="true" />}
                                {item}
                              </button>
                            );
                          })}
                        </div>
                        <p className="field-hint">
                          En az 2, en fazla 10 banka seçin. {compareBanks.length} seçili.
                        </p>
                      </fieldset>
                      <div className="grid gap-4 sm:grid-cols-2">
                        <Field label="İşlem kategorisi">
                          <select
                            className="select-control"
                            required
                            value={compareCategory}
                            onChange={(event) => setCompareCategory(event.target.value)}
                          >
                            {categories.map((item) => (
                              <option key={item.value} value={item.value}>{item.label}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="İşlem kanalı">
                          <select
                            className="select-control"
                            value={compareChannel}
                            onChange={(event) => setCompareChannel(event.target.value)}
                          >
                            <option value="">Tüm kanallar</option>
                            {channels.map((item) => (
                              <option key={item.value} value={item.value}>{item.label}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="Para birimi">
                          <select
                            className="select-control"
                            value={compareCurrency}
                            onChange={(event) => setCompareCurrency(event.target.value)}
                          >
                            <option value="">Fark etmez</option>
                            {currencies.map((item) => (
                              <option key={item.value} value={item.value}>{item.label}</option>
                            ))}
                          </select>
                        </Field>
                        <Field label="Tarife yürürlük tarihi">
                          <div className="input-with-icon">
                            <CalendarDays size={16} aria-hidden="true" />
                            <Input
                              className="input-with-icon-control"
                              type="date"
                              value={compareDate}
                              onChange={(event) => setCompareDate(event.target.value)}
                              aria-label="Tarife yürürlük tarihi"
                            />
                          </div>
                        </Field>
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                        <p className="flex items-center gap-2 text-xs text-slate-500">
                          <ShieldCheck size={15} className="text-teal-700" aria-hidden="true" />
                          Doğrulanamayan ücret farkları gösterilmez.
                        </p>
                        <Button
                          type="submit"
                          size="lg"
                          disabled={
                            loading ||
                            metadataLoading ||
                            Boolean(metadataError) ||
                            compareBanks.length < 2
                          }
                        >
                          {loading ? (
                            <LoaderCircle className="animate-spin" size={17} aria-hidden="true" />
                          ) : (
                            <ArrowLeftRight size={17} aria-hidden="true" />
                          )}
                          {loading ? "Karşılaştırılıyor" : "Karşılaştır"}
                          {!loading ? <ArrowRight size={16} aria-hidden="true" /> : null}
                        </Button>
                      </div>
                    </form>
                  </CardContent>
                </>
              )}
            </Card>

            {metadataError ? (
              <div className="error-banner" role="alert">
                <CircleAlert size={18} aria-hidden="true" />
                <div className="min-w-0 flex-1">
                  <p className="font-semibold">API bağlantısı kurulamadı</p>
                  <p className="mt-1 text-sm">{metadataError}</p>
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setMetadataAttempt((attempt) => attempt + 1)}
                >
                  <RefreshCw size={14} aria-hidden="true" />
                  Yeniden dene
                </Button>
              </div>
            ) : null}
            {requestError ? (
              <div className="error-banner" role="alert">
                <CircleAlert size={18} aria-hidden="true" />
                <p className="min-w-0 flex-1 text-sm">{requestError}</p>
              </div>
            ) : null}
            {answer && searchResults ? (
              <SearchOutcome answer={answer} results={searchResults} />
            ) : null}
            {comparison ? <ComparisonOutcome result={comparison} /> : null}
          </div>

          <aside className="workspace-aside">
            <Card className="aside-card">
              <CardHeader>
                <div className="flex items-center gap-2">
                  <span className="aside-icon"><ShieldCheck size={17} aria-hidden="true" /></span>
                  <CardTitle className="text-base">Güvenilir cevap nasıl oluşur?</CardTitle>
                </div>
              </CardHeader>
              <CardContent className="space-y-4">
                {[
                  ["Kaynağa bağlı", "Her ücret, tarife PDF'i ve sayfa numarasıyla gösterilir."],
                  ["Deterministik", "Tutarlar üretken yapay zekâ tarafından tahmin edilmez."],
                  ["Temkinli kıyas", "Uyumlu olmayan ücretler için fark hesaplanmaz."],
                ].map(([title, description], index) => (
                  <div className="trust-point" key={title}>
                    <span className="trust-index">0{index + 1}</span>
                    <div>
                      <p className="text-sm font-semibold text-slate-800">{title}</p>
                      <p className="mt-1 text-xs leading-5 text-slate-500">{description}</p>
                    </div>
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card className="aside-card">
              <CardHeader className="pb-3">
                <div className="flex items-center gap-2">
                  <span className="aside-icon"><Building2 size={17} aria-hidden="true" /></span>
                  <CardTitle className="text-base">Sistemdeki bankalar</CardTitle>
                </div>
              </CardHeader>
              <CardContent>
                {metadataLoading ? (
                  <div className="flex items-center gap-2 text-sm text-slate-500">
                    <LoaderCircle size={15} className="animate-spin" aria-hidden="true" />
                    Bankalar yükleniyor
                  </div>
                ) : banks.length ? (
                  <div className="flex flex-wrap gap-2">
                    {banks.map((item) => (
                      <Badge variant="outline" key={item}>{item}</Badge>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-slate-500">Banka listesi alınamadı.</p>
                )}
                {health ? (
                  <div className="mt-4 flex items-center gap-2 border-t border-slate-100 pt-3 text-xs text-slate-500">
                    <Check size={14} className="text-teal-700" aria-hidden="true" />
                    {health.app_name} · v{health.version}
                  </div>
                ) : null}
              </CardContent>
            </Card>

            <div className="aside-note">
              <CircleAlert size={16} aria-hidden="true" />
              <p>
                Bilgiler yüklenmiş tarifelerle sınırlıdır. Güncel resmi tarife
                belgesini kontrol etmeyi unutmayın.
              </p>
            </div>
          </aside>
        </div>
      </main>

      <footer className="app-footer">
        <div className="container flex flex-wrap items-center justify-between gap-3">
          <span>ÜcretPusula <span className="text-slate-400">·</span> Kaynak odaklı finansal bilgi</span>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <span className="flex items-center gap-1.5">
              <ShieldCheck size={14} aria-hidden="true" />
              Yanıtlar tarife kayıtlarıyla sınırlandırılır.
            </span>
            <a
              className="bilge-attribution"
              href="https://bilge.gov.tr/license"
              target="_blank"
              rel="noreferrer"
            >
              Bilge ile geliştirilmiştir
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
