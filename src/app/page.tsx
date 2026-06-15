"use client";

import { type FormEvent, type ReactNode, useState } from "react";

type FlaggedEvent = {
  startSeconds: number;
  endSeconds: number;
  startTimestamp: string;
  endTimestamp: string;
  confidence: number;
  reason: string;
};

type AnalysisResponse = {
  sourceFile: string;
  sampleFps: number;
  refinementFps: number;
  analyzedFrames: number;
  estimatedDurationSeconds: number;
  personFrameRatio: number;
  detectionModel: string;
  flaggedEvents: FlaggedEvent[];
  note: string;
  error?: string;
};

type TabId = "analyze" | "results" | "how-it-works";

type TabDefinition = {
  id: TabId;
  label: string;
};

type Step = {
  title: string;
  detail: string;
};

type Setting = {
  label: string;
  value: string;
};

const TABS: TabDefinition[] = [
  {
    id: "analyze",
    label: "Analyze",
  },
  {
    id: "results",
    label: "Results",
  },
  {
    id: "how-it-works",
    label: "How it works",
  },
];

const PIPELINE_STEPS: Step[] = [
  {
    title: "Video",
    detail: "The uploaded clip is prepared for analysis.",
  },
  {
    title: "Low-light Enhancement",
    detail: "Frames are lightly enhanced so dim footage is easier to inspect.",
  },
  {
    title: "Coarse Person Scan",
    detail: "Frames are checked quickly to find likely person windows.",
  },
  {
    title: "Window Refinement",
    detail: "Candidate windows are rescanned for tighter start and end times.",
  },
  {
    title: "Timestamp Flagging",
    detail: "Refined review windows are returned for review.",
  },
];

const ANALYSIS_SETTINGS: Setting[] = [
  { label: "Scan", value: "10 fps" },
  { label: "Refine", value: "15 fps" },
  { label: "Detector", value: "YOLOv10n" },
  { label: "Output", value: "Time windows" },
];

function formatSeconds(total: number) {
  const seconds = Math.max(0, Math.floor(total));
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  return [h, m, s].map((v) => String(v).padStart(2, "0")).join(":");
}

function formatRange(startTimestamp: string, endTimestamp: string) {
  return `${startTimestamp} to ${endTimestamp}`;
}

function MetricCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail?: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3">
      <p className="text-[11px] font-semibold uppercase tracking-[0.24em] text-slate-500">
        {label}
      </p>
      <p className="mt-2 break-words text-sm font-semibold text-slate-950">{value}</p>
      {detail ? <p className="mt-1 text-xs leading-5 text-slate-500">{detail}</p> : null}
    </div>
  );
}

function PipelineItem({ index, step }: { index: number; step: Step }) {
  return (
    <li className="flex gap-4 rounded-2xl border border-slate-200 bg-white p-4">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-sky-100 text-sm font-semibold text-sky-700">
        {String(index + 1).padStart(2, "0")}
      </span>
      <div>
        <p className="font-medium text-slate-950">{step.title}</p>
        <p className="mt-1 text-sm leading-6 text-slate-600">{step.detail}</p>
      </div>
    </li>
  );
}

function TabButton({
  tab,
  active,
  onClick,
}: {
  tab: TabDefinition;
  active: boolean;
  onClick: (id: TabId) => void;
}) {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={active}
      aria-controls={`panel-${tab.id}`}
      id={`tab-${tab.id}`}
      onClick={() => onClick(tab.id)}
      className={`w-full rounded-2xl px-4 py-3 text-left transition ${
        active
          ? "bg-white text-slate-950 shadow-sm ring-1 ring-slate-200"
          : "bg-transparent text-slate-500 hover:bg-white/70 hover:text-slate-900"
      }`}
    >
      <span className="block text-sm font-semibold">{tab.label}</span>
    </button>
  );
}

function AnalyzePanel({
  fileLabel,
  canSubmit,
  isAnalyzing,
  onSubmit,
  onFileChange,
  hasResult,
  onViewResults,
}: {
  fileLabel: ReactNode;
  canSubmit: boolean;
  isAnalyzing: boolean;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  onFileChange: (file: File | null) => void;
  hasResult: boolean;
  onViewResults: () => void;
}) {
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.08fr)_minmax(0,0.92fr)]">
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-[0_12px_40px_rgba(15,23,42,0.04)] md:p-8">
        <h3 className="mt-5 text-2xl font-semibold tracking-tight text-slate-950">
          Upload a clip
        </h3>
        <p className="mt-3 text-sm leading-7 text-slate-600">
          Upload a clip and review the flagged time windows.
        </p>

        <form className="mt-8 grid gap-4" onSubmit={onSubmit}>
          <label
            htmlFor="video-upload"
            className="group flex cursor-pointer flex-col gap-4 rounded-3xl border border-dashed border-slate-300 bg-slate-50/70 p-5 transition hover:border-sky-300 hover:bg-sky-50/60"
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-sm font-medium text-slate-950">Video upload</p>
                <p className="mt-1 text-xs text-slate-500">MP4, MOV, AVI up to 300 MB</p>
              </div>
              <span className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700 transition group-hover:border-sky-200 group-hover:text-sky-700">
                Browse
              </span>
            </div>
            <input
              id="video-upload"
              type="file"
              accept="video/*"
              onChange={(e) => onFileChange(e.target.files?.[0] || null)}
              className="sr-only"
            />
            {fileLabel}
          </label>

          <button
            type="submit"
            disabled={!canSubmit}
            className="inline-flex items-center justify-center rounded-2xl bg-slate-950 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isAnalyzing ? "Analyzing Video..." : "Upload and Analyze"}
          </button>

        </form>

        {hasResult ? (
          <button
            type="button"
            onClick={onViewResults}
            className="mt-6 inline-flex items-center rounded-full border border-sky-200 bg-sky-50 px-4 py-2 text-xs font-semibold text-sky-700 transition hover:border-sky-300 hover:bg-sky-100"
          >
            Jump to latest results
          </button>
        ) : null}
      </section>

      <aside className="grid gap-3 sm:grid-cols-2">
        {ANALYSIS_SETTINGS.map((setting) => (
          <MetricCard key={setting.label} label={setting.label} value={setting.value} />
        ))}
      </aside>
    </div>
  );
}

function ResultsPanel({
  result,
  onGoToAnalyze,
}: {
  result: AnalysisResponse | null;
  onGoToAnalyze: () => void;
}) {
  if (!result) {
    return (
      <div className="rounded-3xl border border-slate-200 bg-slate-50 p-8">
        <h3 className="mt-3 text-2xl font-semibold tracking-tight text-slate-950">
          No analysis yet
        </h3>
        <p className="mt-3 text-sm leading-7 text-slate-600">Run an analysis to see results.</p>
        <button
          type="button"
          onClick={onGoToAnalyze}
          className="mt-6 inline-flex items-center rounded-2xl bg-slate-950 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-800"
        >
          Go to Analyze
        </button>
      </div>
    );
  }

  return (
    <div className="grid gap-6">
      <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
        <div>
          <h3 className="mt-3 text-2xl font-semibold tracking-tight text-slate-950">
            Review flagged time windows
          </h3>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <MetricCard
          label="File"
          value={result.sourceFile}
          detail={formatSeconds(result.estimatedDurationSeconds)}
        />
        <MetricCard
          label="Frames analyzed"
          value={String(result.analyzedFrames)}
        />
        <MetricCard
          label="Scan FPS"
          value={`${result.sampleFps} fps`}
          detail={`Refines at ${result.refinementFps} fps`}
        />
        <MetricCard
          label="Person-frame ratio"
          value={`${(result.personFrameRatio * 100).toFixed(0)}%`}
        />
        <MetricCard label="Detector" value={result.detectionModel} />
      </div>

      <div className="rounded-3xl border border-slate-200 bg-white shadow-[0_12px_40px_rgba(15,23,42,0.04)]">
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4 md:px-8">
          <h4 className="text-lg font-semibold text-slate-950">Flagged windows</h4>
          <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
            {result.flaggedEvents.length} events
          </span>
        </div>

        {result.flaggedEvents.length > 0 ? (
          <div className="divide-y divide-slate-200">
            {result.flaggedEvents.map((event, index) => (
              <article
                key={`${event.startTimestamp}-${event.endTimestamp}-${index}`}
                className="grid gap-4 px-6 py-5 md:grid-cols-[minmax(0,1.1fr)_140px_minmax(0,1fr)] md:px-8"
              >
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                    Time range
                  </p>
                  <p className="mt-2 text-base font-medium text-slate-950">
                    {formatRange(event.startTimestamp, event.endTimestamp)}
                  </p>
                </div>
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                    Confidence
                  </p>
                  <p className="mt-2 inline-flex rounded-full bg-sky-50 px-3 py-1 text-sm font-semibold text-sky-700">
                    {Math.round(event.confidence * 100)}%
                  </p>
                </div>
                <div>
                  <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                    Reason
                  </p>
                  <p className="mt-2 text-sm leading-6 text-slate-600">{event.reason}</p>
                </div>
              </article>
            ))}
          </div>
        ) : (
          <div className="px-6 py-10 text-sm text-slate-600 md:px-8">
            No likely person events were flagged in this clip.
          </div>
        )}
      </div>
    </div>
  );
}

function HowItWorksPanel() {
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1.08fr)_minmax(0,0.92fr)]">
      <section className="rounded-3xl border border-slate-200 bg-white p-6 shadow-[0_12px_40px_rgba(15,23,42,0.04)] md:p-8">
        <div className="mt-4 rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs leading-6 text-slate-600">
          Video → Low-light Enhancement → Coarse Person Scan → Window Refinement →
          Timestamp Flagging
        </div>

        <ol className="mt-6 space-y-3">
          {PIPELINE_STEPS.map((step, index) => (
            <PipelineItem key={step.title} index={index} step={step} />
          ))}
        </ol>
      </section>

      <aside className="rounded-3xl border border-amber-200 bg-amber-50 p-6">
        <p className="font-semibold text-amber-900">Note</p>
        <p className="mt-2 text-sm leading-6 text-amber-900/80">
          Person presence only, not identity matching.
        </p>
      </aside>
    </div>
  );
}

export default function Home() {
  const [activeTab, setActiveTab] = useState<TabId>("analyze");
  const [file, setFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  const canSubmit = Boolean(file) && !isAnalyzing;

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file) {
      return;
    }

    setIsAnalyzing(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("video", file);

      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      const payload = (await response.json()) as AnalysisResponse;
      if (!response.ok) {
        throw new Error(payload.error || "Upload failed.");
      }

      setResult(payload);
      setActiveTab("results");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error.");
    } finally {
      setIsAnalyzing(false);
    }
  }

  const fileLabel = file ? (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 text-sm">
      <p className="font-medium text-slate-950">{file.name}</p>
      <p className="mt-1 text-xs text-slate-500">
        {(file.size / (1024 * 1024)).toFixed(1)} MB selected
      </p>
    </div>
  ) : (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 text-sm text-slate-500">
      Choose a clip to analyze.
    </div>
  );

  return (
    <main className="relative min-h-screen overflow-hidden bg-white text-slate-900">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-72 bg-[radial-gradient(circle_at_top,rgba(37,99,235,0.08),transparent_60%)]" />
      <div className="pointer-events-none absolute -right-20 top-28 h-72 w-72 rounded-full bg-slate-100 blur-3xl" />
      <div className="pointer-events-none absolute left-0 top-72 h-56 w-56 rounded-full bg-sky-50 blur-3xl" />

      <div className="relative mx-auto flex w-full max-w-6xl flex-1 flex-col px-4 py-6 md:px-8 lg:py-10">
        <header className="flex flex-col gap-6 border-b border-slate-200 pb-6 md:flex-row md:items-end md:justify-between">
          <div className="max-w-3xl">
            <h1 className="mt-3 font-[family-name:var(--font-display)] text-4xl font-semibold tracking-tight text-slate-950 md:text-6xl">
              Intrusion Window Finder
            </h1>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 md:min-w-[560px] lg:grid-cols-4">
            <MetricCard label="Scan" value="10 fps" />
            <MetricCard label="Refine" value="15 fps" />
            <MetricCard label="Detector" value="YOLOv10n" />
            <MetricCard label="Output" value="Time windows" />
          </div>
        </header>

        <section className="mt-8 rounded-[1.75rem] border border-slate-200 bg-white shadow-[0_12px_40px_rgba(15,23,42,0.06)]">
          <div className="grid lg:grid-cols-[280px_minmax(0,1fr)]">
            <aside className="border-b border-slate-200 bg-slate-50/70 px-4 py-5 md:px-6 lg:border-b-0 lg:border-r lg:px-6 lg:py-6">
              <div className="lg:sticky lg:top-6">
                <h2 className="text-lg font-semibold tracking-tight text-slate-950">Workspace</h2>

                <div
                  role="tablist"
                  aria-orientation="vertical"
                  aria-label="Intrusion window finder tabs"
                  className="mt-6 flex flex-col gap-2"
                >
                  {TABS.map((tab) => (
                    <TabButton
                      key={tab.id}
                      tab={tab}
                      active={activeTab === tab.id}
                      onClick={setActiveTab}
                    />
                  ))}
                </div>
              </div>
            </aside>

            <div
              id={`panel-${activeTab}`}
              role="tabpanel"
              aria-labelledby={`tab-${activeTab}`}
              className="px-4 py-6 md:px-8 lg:p-8"
            >
              {activeTab === "analyze" ? (
                <AnalyzePanel
                  fileLabel={fileLabel}
                  canSubmit={canSubmit}
                  isAnalyzing={isAnalyzing}
                  onSubmit={onSubmit}
                  onFileChange={setFile}
                  hasResult={Boolean(result)}
                  onViewResults={() => setActiveTab("results")}
                />
              ) : null}

              {activeTab === "results" ? (
                <ResultsPanel result={result} onGoToAnalyze={() => setActiveTab("analyze")} />
              ) : null}

              {activeTab === "how-it-works" ? <HowItWorksPanel /> : null}
            </div>
          </div>
        </section>

        {error ? (
          <section className="mt-6 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            {error}
          </section>
        ) : null}
      </div>
    </main>
  );
}
