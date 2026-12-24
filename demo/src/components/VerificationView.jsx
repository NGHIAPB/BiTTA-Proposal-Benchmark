import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  Cpu,
  Loader2,
  Play,
  RefreshCw,
  Server,
  Square,
  XCircle,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'

const STORAGE_KEY = 'bitta_live_backend_url'
const TARGET_BASELINE = 62.71
const TARGET_PROPOSAL = 64.16

const CORRUPTIONS_15 = [
  'gaussian_noise',
  'shot_noise',
  'impulse_noise',
  'defocus_blur',
  'glass_blur',
  'motion_blur',
  'zoom_blur',
  'snow',
  'frost',
  'fog',
  'brightness',
  'contrast',
  'elastic_transform',
  'pixelate',
  'jpeg_compression',
]

function normalizeBaseUrl(raw) {
  return String(raw || '').trim().replace(/\/+$/, '')
}

function sampleStd(values) {
  if (!values || values.length < 2) return 0
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (values.length - 1)
  return Math.sqrt(variance)
}

function StatusBadge({ passed, testId, passLabel = 'ĐẠT', failLabel = 'CHƯA ĐẠT' }) {
  return (
    <span
      data-testid={testId}
      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono-num text-xs font-semibold ${
        passed
          ? 'border-emerald-500/45 bg-emerald-500/15 text-emerald-300'
          : 'border-rose-500/45 bg-rose-500/15 text-rose-300'
      }`}
    >
      {passed ? <CheckCircle2 className="h-3.5 w-3.5" /> : <XCircle className="h-3.5 w-3.5" />}
      {passed ? passLabel : failLabel}
    </span>
  )
}

function NeutralBadge({ label }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-600/60 bg-slate-800/70 px-3 py-1 font-mono-num text-xs font-medium text-slate-300">
      {label}
    </span>
  )
}

function RunMetaChips({ runCount, corruption, offset, seed, batches, images }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 font-mono-num text-[11px]">
      <span className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-200">
        Run #{runCount}
      </span>
      <span className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-slate-200">
        Corruption: <strong className="text-sky-300">{corruption}</strong>
      </span>
      <span className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-slate-200">
        Offset: <strong className="text-slate-100">#{offset}</strong>
      </span>
      <span className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-slate-200">
        Seed: <strong className="text-slate-100">{seed}</strong>
      </span>
      {batches != null && images != null && (
        <span className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-slate-300">
          {batches} batch ({Number(images).toLocaleString()} ảnh)
        </span>
      )}
    </div>
  )
}

function SelectedThumbGrid({ thumbs, accent = 'sky', showCalibrated = false }) {
  if (!thumbs || thumbs.length === 0) return null
  const borderClass = accent === 'emerald' ? 'border-emerald-500/40' : 'border-sky-500/40'
  const idxColor = accent === 'emerald' ? 'text-emerald-300' : 'text-sky-300'

  return (
    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
      {thumbs.map((item) => (
        <div
          key={`thumb-${accent}-${item.idx}`}
          className={`flex flex-col gap-1.5 rounded-xl border ${borderClass} bg-slate-950/70 p-2`}
        >
          <div className="flex items-center justify-between">
            <span className={`font-mono-num text-[11px] font-semibold ${idxColor}`}>#{item.idx}</span>
            <span
              className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold ${
                item.is_correct
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'bg-rose-500/20 text-rose-300'
              }`}
            >
              {item.is_correct ? 'Đúng' : 'Sai'}
            </span>
          </div>
          <div className="overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
            <img
              src={item.img_b64}
              alt={`Sample #${item.idx} - ${item.gt_name}`}
              className="h-20 w-full object-contain [image-rendering:pixelated]"
            />
          </div>
          <div className="space-y-0.5 text-[10px] leading-tight">
            <div className="truncate text-slate-300" title={item.pred_name}>
              Dự đoán: <strong className="text-slate-100">{item.pred_name}</strong>
            </div>
            <div className="truncate text-slate-400" title={item.gt_name}>
              Nhãn thật: {item.gt_name}
            </div>
            <div className="pt-0.5 font-mono-num text-slate-300">
              C(x) = {Number(item.conf).toFixed(4)}
            </div>
            {showCalibrated && item.p_hat != null && (
              <div className="font-mono-num text-emerald-300">
                p̂ = {Number(item.p_hat).toFixed(4)} · h<sub>b</sub> = {Number(item.h_b).toFixed(4)}
              </div>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}

function PreCalibTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null
  const row = payload[0].payload
  return (
    <div className="glass-card rounded-xl p-2.5 text-xs shadow-2xl">
      <div className="font-mono-num font-semibold text-slate-100">Sample #{row.idx}</div>
      <div className="mt-1 space-y-0.5 font-mono-num text-[11px] text-slate-300">
        <div>C(x) = {Number(row.conf).toFixed(4)}</div>
        <div>Hạng thấp nhất: #{row.rank_lowest_conf}</div>
        {row.selected && <div className="font-semibold text-sky-300">Được chọn (Top-3 thấp nhất)</div>}
      </div>
    </div>
  )
}

function PostCalibTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null
  const row = payload[0].payload
  return (
    <div className="glass-card rounded-xl p-2.5 text-xs shadow-2xl">
      <div className="font-mono-num font-semibold text-slate-100">Sample #{row.idx}</div>
      <div className="mt-1 space-y-0.5 font-mono-num text-[11px] text-slate-300">
        <div>C(x) = {Number(row.conf).toFixed(4)}</div>
        <div>p̂ = {Number(row.p_hat).toFixed(4)}</div>
        <div>|p̂ − 0,5| = {Number(row.dist_05).toFixed(4)}</div>
        <div>
          h<sub>b</sub>(p̂) = {Number(row.h_b).toFixed(4)}
        </div>
        {row.selected && <div className="font-semibold text-emerald-300">Được chọn sau hiệu chuẩn</div>}
        {!row.selected && row.selected_pre && (
          <div className="font-semibold text-amber-300">Top-3 trước hiệu chuẩn (không chọn sau Platt)</div>
        )}
      </div>
    </div>
  )
}

const STEP_LABELS = {
  evaluation_online: '1. evaluation_online',
  pre_active_sample_selection: '2. pre_active_sample_selection (BN)',
  active_sample_selection: '3. active_sample_selection',
  test_time_adaptation: '4. test_time_adaptation',
}

export default function VerificationView({ continuousData, backendGate }) {
  const [backendUrl, setBackendUrl] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_KEY) || ''
    } catch {
      return ''
    }
  })
  const [healthState, setHealthState] = useState({ state: 'idle', data: null, error: null })

  const [selectionResult, setSelectionResult] = useState(null)
  const [selectionRunCount, setSelectionRunCount] = useState(0)
  const [selectionRunning, setSelectionRunning] = useState(false)
  const [selectionError, setSelectionError] = useState(null)

  const [preBnResult, setPreBnResult] = useState(null)
  const [preBnRunCount, setPreBnRunCount] = useState(0)
  const [preBnRunning, setPreBnRunning] = useState(false)
  const [preBnError, setPreBnError] = useState(null)

  const [showAllCorruptions, setShowAllCorruptions] = useState(false)

  // Live CIFAR-100-C Continuous reproduction state (persistent Background Job)
  const [reproSeedMode, setReproSeedMode] = useState('0') // '0' | '1' | '2' | 'all'
  const [reproSamples, setReproSamples] = useState(9984)
  const [reproJobId, setReproJobId] = useState(null)
  const [reproJobStatus, setReproJobStatus] = useState('idle') // 'idle' | 'running' | 'completed' | 'cancelled' | 'failed' | 'interrupted'
  const [reproRunning, setReproRunning] = useState(false)
  const [reproDisconnected, setReproDisconnected] = useState(false)
  const [reproUpdatedAt, setReproUpdatedAt] = useState(null)
  const [reproError, setReproError] = useState(null)
  const [reproProgress, setReproProgress] = useState(null)
  const [reproSeedResults, setReproSeedResults] = useState([]) // [{ seed, baseline, proposal, elapsedS, samplesPerCorr }]

  const pollTimerRef = useRef(null)

  const normalizedUrl = useMemo(() => normalizeBaseUrl(backendUrl), [backendUrl])

  function applyJobSnapshot(job) {
    if (!job || !job.job_id) return
    const status = job.status || 'idle'
    const isRunning = status === 'running'
    setReproJobId(job.job_id)
    setReproJobStatus(status)
    setReproRunning(isRunning)
    setReproUpdatedAt(job.updated_at || null)
    setReproError(job.error || null)

    if (isRunning && job.progress) {
      setReproProgress({
        seed: job.progress.seed ?? 0,
        seedIdx: job.progress.seed_idx ?? 1,
        totalSeeds: job.progress.total_seeds ?? 1,
        processedImages: job.progress.processed_images ?? 0,
        totalImages: job.progress.total_images ?? 0,
        corruption: job.progress.corruption || '',
        baseline: job.progress.baseline != null ? Number(job.progress.baseline) : null,
        proposal: job.progress.proposal != null ? Number(job.progress.proposal) : null,
      })
    } else if (!isRunning) {
      setReproProgress(null)
    }

    if (Array.isArray(job.seed_results)) {
      const mapped = job.seed_results.map((r) => ({
        seed: r.seed,
        baseline: r.baseline != null ? Number(r.baseline) : null,
        proposal: r.proposal != null ? Number(r.proposal) : null,
        elapsedS: r.elapsed_s ?? null,
        samplesPerCorr: r.samples_per_corruption ?? job.samples_per_corruption ?? reproSamples,
        totalImages: r.total_images ?? 0,
      }))
      setReproSeedResults(mapped)
    }
  }

  async function fetchLatestReproJob(baseUrl) {
    const clean = normalizeBaseUrl(baseUrl)
    if (!clean) return
    try {
      const res = await fetch(`${clean}/api/jobs/repro/latest`)
      if (!res.ok) return
      const json = await res.json()
      if (json?.job) {
        setReproDisconnected(false)
        applyJobSnapshot(json.job)
      }
    } catch {
      // Ignore transient lookup failures on initial load
    }
  }

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, backendUrl)
    } catch {
      // Ignore storage errors
    }
  }, [backendUrl])

  useEffect(() => {
    if (backendGate?.online && backendGate?.backendUrl) {
      const clean = normalizeBaseUrl(backendGate.backendUrl)
      if (clean) {
        setBackendUrl(clean)
        setHealthState({ state: 'connected', data: backendGate.health || null, error: null })
      }
    }
  }, [backendGate?.online, backendGate?.backendUrl, backendGate?.health])

  useEffect(() => {
    if (normalizedUrl) {
      fetchLatestReproJob(normalizedUrl)
    }
  }, [normalizedUrl])

  useEffect(() => {
    if (!reproRunning || !reproJobId || !normalizedUrl) {
      if (pollTimerRef.current) {
        clearInterval(pollTimerRef.current)
        pollTimerRef.current = null
      }
      return
    }

    let cancelled = false
    async function pollOnce() {
      try {
        const res = await fetch(`${normalizedUrl}/api/jobs/repro/${encodeURIComponent(reproJobId)}`)
        if (!res.ok) {
          if (res.status === 404) {
            if (!cancelled) {
              setReproRunning(false)
              setReproProgress(null)
              setReproDisconnected(false)
            }
            return
          }
          throw new Error(`HTTP ${res.status}`)
        }
        const job = await res.json()
        if (!cancelled) {
          setReproDisconnected(false)
          applyJobSnapshot(job)
        }
      } catch {
        // Keep job marked as running on transient network drop; auto-retry next tick.
        if (!cancelled) {
          setReproDisconnected(true)
        }
      }
    }

    pollOnce()
    pollTimerRef.current = setInterval(pollOnce, 2000)

    return () => {
      cancelled = true
      if (pollTimerRef.current) {
        clearInterval(pollTimerRef.current)
        pollTimerRef.current = null
      }
    }
  }, [reproRunning, reproJobId, normalizedUrl])

  async function handleCheckHealth() {
    if (!normalizedUrl) {
      setHealthState({ state: 'error', data: null, error: 'Chưa nhập Backend URL' })
      return
    }
    setHealthState({ state: 'checking', data: null, error: null })
    try {
      const res = await fetch(`${normalizedUrl}/api/health`)
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      setHealthState({ state: 'connected', data, error: null })
      fetchLatestReproJob(normalizedUrl)
    } catch (err) {
      setHealthState({ state: 'error', data: null, error: err.message || 'Kết nối thất bại' })
    }
  }

  async function handleRunSelectionVerify() {
    if (!normalizedUrl) return
    setSelectionRunning(true)
    setSelectionError(null)
    try {
      const res = await fetch(`${normalizedUrl}/api/verify/selection`, {
        method: 'POST',
      })
      if (!res.ok) {
        let msg = `HTTP ${res.status}`
        try {
          const errJson = await res.json()
          msg = errJson?.error || errJson?.detail || msg
        } catch {
          // Keep HTTP status fallback
        }
        throw new Error(msg)
      }
      const data = await res.json()
      setSelectionResult(data)
      setSelectionRunCount((c) => c + 1)
    } catch (err) {
      const msg =
        err.message === 'Failed to fetch'
          ? 'Không kết nối được tới Backend (Failed to fetch). Hãy đảm bảo đã chạy lại Cell 1 (git pull) và Cell 3 trên Google Colab rồi bấm Kiểm tra kết nối.'
          : err.message || 'Không thể chạy kiểm chứng Chọn mẫu trên backend'
      setSelectionError(msg)
    } finally {
      setSelectionRunning(false)
    }
  }

  async function handleRunPreBnVerify() {
    if (!normalizedUrl) return
    setPreBnRunning(true)
    setPreBnError(null)
    try {
      const res = await fetch(`${normalizedUrl}/api/verify/pre-bn`, {
        method: 'POST',
      })
      if (!res.ok) {
        let msg = `HTTP ${res.status}`
        try {
          const errJson = await res.json()
          msg = errJson?.error || errJson?.detail || msg
        } catch {
          // Keep HTTP status fallback
        }
        throw new Error(msg)
      }
      const data = await res.json()
      setPreBnResult(data)
      setPreBnRunCount((c) => c + 1)
    } catch (err) {
      const msg =
        err.message === 'Failed to fetch'
          ? 'Không kết nối được tới Backend (Failed to fetch). Hãy đảm bảo đã chạy lại Cell 1 (git pull) và Cell 3 trên Google Colab rồi bấm Kiểm tra kết nối.'
          : err.message || 'Không thể chạy kiểm chứng BatchNorm trên backend'
      setPreBnError(msg)
    } finally {
      setPreBnRunning(false)
    }
  }

  async function handleStopRepro() {
    if (!normalizedUrl || !reproJobId) {
      setReproRunning(false)
      setReproProgress(null)
      return
    }
    try {
      const res = await fetch(`${normalizedUrl}/api/jobs/repro/${encodeURIComponent(reproJobId)}/cancel`, {
        method: 'POST',
      })
      if (res.ok) {
        const job = await res.json()
        setReproDisconnected(false)
        applyJobSnapshot(job)
      }
    } catch {
      setReproError('Không gửi được lệnh dừng do mất kết nối mạng. Thử lại khi có mạng.')
    }
  }

  async function handleStartRepro() {
    if (!normalizedUrl) {
      setReproError('Vui lòng nhập Backend URL trước khi chạy tái lập Live.')
      return
    }
    setReproError(null)
    setReproDisconnected(false)
    try {
      const params = new URLSearchParams({
        seeds: reproSeedMode,
        samples_per_corruption: String(reproSamples),
      })
      const res = await fetch(`${normalizedUrl}/api/jobs/repro?${params.toString()}`, {
        method: 'POST',
      })
      if (!res.ok) {
        let msg = `HTTP ${res.status}`
        try {
          const errJson = await res.json()
          msg = errJson?.error || errJson?.detail || msg
        } catch {
          // Keep HTTP status fallback
        }
        throw new Error(msg)
      }
      const job = await res.json()
      applyJobSnapshot(job)
    } catch (err) {
      setReproError(err.message || 'Không thể khởi tạo Background Job trên backend.')
    }
  }

  // Tier 1: Authentic log calculations from continuousData
  const logVerification = useMemo(() => {
    const perCorr = continuousData?.perCorruption
    if (!perCorr) return null
    const corrKeys = Object.keys(perCorr)
    if (!corrKeys.length) return null

    const rows = corrKeys.map((corrId) => {
      const meta = (continuousData.corruptions || []).find((c) => c.id === corrId)
      const base = perCorr[corrId]?.bitta_baseline
      const prop = perCorr[corrId]?.bitta_proposal
      return {
        id: corrId,
        name: meta?.name || corrId,
        baseSeeds: base?.seeds || [0, 0, 0],
        propSeeds: prop?.seeds || [0, 0, 0],
        baseMean: base?.mean ?? 0,
        propMean: prop?.mean ?? 0,
        delta: Number(((prop?.mean ?? 0) - (base?.mean ?? 0)).toFixed(2)),
      }
    })

    const seedSummaries = [0, 1, 2].map((s) => {
      const bAvg = rows.reduce((sum, r) => sum + (r.baseSeeds[s] ?? 0), 0) / rows.length
      const pAvg = rows.reduce((sum, r) => sum + (r.propSeeds[s] ?? 0), 0) / rows.length
      return {
        seed: s,
        baseline: Number(bAvg.toFixed(2)),
        proposal: Number(pAvg.toFixed(2)),
        delta: Number((pAvg - bAvg).toFixed(2)),
      }
    })

    const baseMethodMean =
      (continuousData.methods || []).find((m) => m.id === 'bitta_baseline')?.mean ??
      Number((seedSummaries.reduce((a, b) => a + b.baseline, 0) / 3).toFixed(2))
    const propMethodMean =
      (continuousData.methods || []).find((m) => m.id === 'bitta_proposal')?.mean ??
      Number((seedSummaries.reduce((a, b) => a + b.proposal, 0) / 3).toFixed(2))

    const baseStd = Number(sampleStd(seedSummaries.map((s) => s.baseline)).toFixed(2))
    const propStd = Number(sampleStd(seedSummaries.map((s) => s.proposal)).toFixed(2))

    return {
      rows,
      seedSummaries,
      baseMean: Number(baseMethodMean.toFixed(2)),
      propMean: Number(propMethodMean.toFixed(2)),
      baseStd,
      propStd,
      delta: Number((propMethodMean - baseMethodMean).toFixed(2)),
      baseMatched: Math.abs(baseMethodMean - TARGET_BASELINE) <= 0.01,
      propMatched: Math.abs(propMethodMean - TARGET_PROPOSAL) <= 0.01,
    }
  }, [continuousData])

  const preSamples = selectionResult?.pre_calibration?.samples || []
  const postSamples = selectionResult?.post_calibration?.samples || []
  const preSelectedRows = useMemo(
    () =>
      preSamples
        .filter((s) => s.selected)
        .sort((a, b) => a.conf - b.conf),
    [preSamples]
  )
  const postSelectedRows = useMemo(
    () =>
      postSamples
        .filter((s) => s.selected)
        .sort((a, b) => a.dist_05 - b.dist_05),
    [postSamples]
  )

  const postScatterGroups = useMemo(() => {
    const selected = []
    const preOnly = []
    const rest = []
    for (const s of postSamples) {
      if (s.selected) selected.push(s)
      else if (s.selected_pre) preOnly.push(s)
      else rest.push(s)
    }
    return { selected, preOnly, rest }
  }, [postSamples])

  const liveMultiSeedMean = useMemo(() => {
    if (reproSeedResults.length < 2) return null
    const validBase = reproSeedResults.filter((r) => r.baseline != null).map((r) => r.baseline)
    const validProp = reproSeedResults.filter((r) => r.proposal != null).map((r) => r.proposal)
    return {
      baseline: validBase.length
        ? Number((validBase.reduce((a, b) => a + b, 0) / validBase.length).toFixed(2))
        : null,
      proposal: validProp.length
        ? Number((validProp.reduce((a, b) => a + b, 0) / validProp.length).toFixed(2))
        : null,
    }
  }, [reproSeedResults])

  const reproProgressPct =
    reproProgress && reproProgress.totalImages > 0
      ? Math.min(100, (reproProgress.processedImages / reproProgress.totalImages) * 100)
      : 0

  return (
    <div className="space-y-5">
      {/* Top Banner & Backend Connection Bar */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-emerald-400/35 bg-emerald-500/15 text-emerald-300">
              <ClipboardCheck className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-100 sm:text-lg">
                Kiểm chứng hai tiêu chí đánh giá của giảng viên hướng dẫn
              </h2>
              <p className="text-xs text-slate-400">
                Tiêu chí 1: Chọn đúng 3 mẫu trước/sau hiệu chuẩn Platt · Tiêu chí 2: Ghi dự đoán trước BatchNorm &amp; tái lập 62,71% / 64,16% trên CIFAR-100-C Continuous.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {selectionResult ? (
              <StatusBadge
                passed={Boolean(selectionResult.passed)}
                passLabel="Chọn mẫu: ĐẠT"
                failLabel="Chọn mẫu: CHƯA ĐẠT"
              />
            ) : (
              <NeutralBadge label="Chọn mẫu: CHƯA CHẠY" />
            )}
            {preBnResult ? (
              <StatusBadge
                passed={Boolean(preBnResult.passed)}
                passLabel="Thứ tự BN: ĐẠT"
                failLabel="Thứ tự BN: CHƯA ĐẠT"
              />
            ) : (
              <NeutralBadge label="Thứ tự BN: CHƯA CHẠY" />
            )}
          </div>
        </div>

        <div className="mt-4 flex flex-col gap-2.5 border-t border-slate-700/60 pt-3.5 sm:flex-row sm:items-center">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-300 sm:shrink-0">
            <Server className="h-4 w-4 text-sky-400" />
            Backend URL:
          </div>
          <input
            type="url"
            value={backendUrl}
            onChange={(e) => setBackendUrl(e.target.value)}
            placeholder="https://xxxx.trycloudflare.com (bắt buộc để chạy trực tiếp Tiêu chí 1 & 2A)"
            className="w-full rounded-xl border border-slate-700 bg-slate-900/80 px-3.5 py-2 font-mono-num text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={handleCheckHealth}
            disabled={healthState.state === 'checking'}
            className="inline-flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-500/15 px-3.5 py-2 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/25 disabled:opacity-50"
          >
            <Activity className="h-3.5 w-3.5" />
            {healthState.state === 'checking' ? 'Đang kiểm tra...' : 'Kiểm tra kết nối'}
          </button>
          {healthState.state === 'connected' && (
            <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono-num text-xs font-medium text-emerald-300">
              <Cpu className="h-3.5 w-3.5" />
              {healthState.data?.gpu_name || healthState.data?.device || 'Online'}
            </span>
          )}
          {healthState.state === 'error' && (
            <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2.5 py-1 text-xs text-rose-300">
              <AlertCircle className="h-3.5 w-3.5" />
              {healthState.error}
            </span>
          )}
        </div>
      </section>

      {/* Section 1: Sample Selection Verification */}
      <section data-testid="verify-selection-section" className="glass-card rounded-2xl p-4 sm:p-5 space-y-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-sm font-bold text-slate-100 sm:text-base">
                Tiêu chí 1 · Kiểm chứng chọn mẫu (Trước &amp; Sau hiệu chuẩn Platt)
              </h3>
              {selectionResult && (
                <StatusBadge passed={Boolean(selectionResult.passed)} testId="selection-pass-badge" />
              )}
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Mỗi lần bấm sẽ chạy một mini-stream ảnh thật CIFAR-100-C ngẫu nhiên (~8 batch = 512 ảnh, random corruption &amp; offset) qua hàm{' '}
              <code className="text-slate-200">DNN.active_sample_selection</code> (k = 3, explore_eps = 0).
              {selectionResult?.platt_params && selectionResult.platt_params.a != null && (
                <span className="ml-1.5 font-mono-num text-emerald-300">
                  Platt fit: a = {selectionResult.platt_params.a}, b = {selectionResult.platt_params.b}
                  {selectionResult.platt_params.fallback ? ' (fallback)' : ` (${selectionResult.platt_params.n_pairs_at_fit} cặp)`}
                </span>
              )}
            </p>
          </div>

          <button
            type="button"
            data-testid="run-verify-selection-btn"
            disabled={!normalizedUrl || selectionRunning}
            onClick={handleRunSelectionVerify}
            title={!normalizedUrl ? 'Kết nối Live GPU Backend để chạy kiểm chứng trực tiếp' : undefined}
            className="inline-flex shrink-0 cursor-pointer items-center justify-center gap-2 rounded-xl border border-emerald-500/45 bg-emerald-500/20 px-4 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/30 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {selectionRunning ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : selectionRunCount > 0 ? (
              <RefreshCw className="h-4 w-4" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            {selectionRunCount > 0
              ? 'Chạy lại với dữ liệu Random mới'
              : 'Chạy kiểm chứng Chọn mẫu (Random)'}
          </button>
        </div>

        {selectionResult && (
          <RunMetaChips
            runCount={selectionRunCount}
            corruption={selectionResult.corruption}
            offset={selectionResult.offset}
            seed={selectionResult.seed}
            batches={selectionResult.batches_run}
            images={selectionResult.images_processed}
          />
        )}

        {selectionError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2 text-xs text-rose-300">
            {selectionError}
          </div>
        )}

        {selectionRunning && !selectionResult ? (
          <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-emerald-500/35 bg-slate-900/40 py-10 text-xs text-emerald-200">
            <Loader2 className="h-5 w-5 animate-spin text-emerald-400" />
            Đang chạy mini-stream ảnh thật CIFAR-100-C ngẫu nhiên (~8 batch) trên GPU Backend...
          </div>
        ) : !selectionResult ? (
          <div className="rounded-xl border border-dashed border-slate-700/80 bg-slate-900/40 px-4 py-8 text-center text-xs text-slate-400">
            {normalizedUrl
              ? 'Nhấn "Chạy kiểm chứng Chọn mẫu (Random)" để lấy ngẫu nhiên một luồng ~8 batch (512 ảnh) CIFAR-100-C thật và kiểm tra trực tiếp Top-3 trước/sau hiệu chuẩn Platt.'
              : 'Tiêu chí 1 chỉ chạy trực tiếp trên Live Backend (không hiển thị bản Offline). Vui lòng kết nối Backend URL từ Google Colab ở thanh trên cùng.'}
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            {/* Pre-calibration */}
            <div className="rounded-xl border border-slate-700/70 bg-slate-900/55 p-3.5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="text-xs font-semibold text-sky-300 sm:text-sm">
                    Trước hiệu chuẩn (Batch #{selectionResult.pre_calibration?.batch_idx ?? 1} · platt_fitted = False)
                  </h4>
                  <p className="font-mono-num text-[11px] text-slate-400">
                    Quy tắc: {selectionResult.pre_calibration.rule} · Top-3: [{selectionResult.pre_calibration.selected_indices.join(', ')}]
                  </p>
                </div>
                <StatusBadge passed={Boolean(selectionResult.pre_calibration.passed)} />
              </div>

              <SelectedThumbGrid
                thumbs={selectionResult.pre_calibration.selected_thumbs}
                accent="sky"
                showCalibrated={false}
              />

              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={preSamples} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid stroke="rgba(148, 163, 184, 0.12)" strokeDasharray="3 3" />
                    <XAxis dataKey="idx" stroke="#94A3B8" tick={{ fontSize: 10 }} tickLine={false} interval={7} />
                    <YAxis domain={[0, 1]} stroke="#94A3B8" tick={{ fontSize: 10 }} tickLine={false} />
                    <Tooltip content={<PreCalibTooltip />} />
                    <Bar dataKey="conf" radius={[2, 2, 0, 0]} isAnimationActive={false}>
                      {preSamples.map((entry) => (
                        <Cell key={`pre-${entry.idx}`} fill={entry.selected ? '#38BDF8' : '#334155'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-700/70 text-[11px] text-slate-400">
                      <th className="py-1.5 pr-2">Idx</th>
                      <th className="py-1.5 pr-2">C(x)</th>
                      <th className="py-1.5 pr-2">Hạng thấp nhất</th>
                      <th className="py-1.5 text-right">Khớp argmin C(x)</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono-num">
                    {preSelectedRows.map((row) => {
                      const ok = selectionResult.pre_calibration.expected_indices.includes(row.idx)
                      return (
                        <tr key={`pre-row-${row.idx}`} className="border-b border-slate-800/70 text-slate-200">
                          <td className="py-1.5 pr-2 font-semibold text-sky-300">#{row.idx}</td>
                          <td className="py-1.5 pr-2">{Number(row.conf).toFixed(4)}</td>
                          <td className="py-1.5 pr-2">#{row.rank_lowest_conf}</td>
                          <td className="py-1.5 text-right">
                            <span className={ok ? 'text-emerald-300' : 'text-rose-300'}>{ok ? '✓ Khớp' : '✗ Lệch'}</span>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Post-calibration */}
            <div className="rounded-xl border border-slate-700/70 bg-slate-900/55 p-3.5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="text-xs font-semibold text-emerald-300 sm:text-sm">
                    Sau hiệu chuẩn (Batch #{selectionResult.post_calibration?.batch_idx ?? 8} · platt_fitted = True)
                  </h4>
                  <p className="font-mono-num text-[11px] text-slate-400">
                    Top-3: [{selectionResult.post_calibration.selected_indices.join(', ')}] · Trùng với argmin C(x): {selectionResult.post_calibration.overlap_with_pre}/3
                  </p>
                </div>
                <StatusBadge passed={Boolean(selectionResult.post_calibration.passed)} />
              </div>

              <SelectedThumbGrid
                thumbs={selectionResult.post_calibration.selected_thumbs}
                accent="emerald"
                showCalibrated={true}
              />

              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                    <CartesianGrid stroke="rgba(148, 163, 184, 0.12)" strokeDasharray="3 3" />
                    <XAxis type="number" dataKey="conf" name="C(x)" domain={[0, 1]} stroke="#94A3B8" tick={{ fontSize: 10 }} tickLine={false} />
                    <YAxis type="number" dataKey="h_b" name="h_b(p̂)" domain={[0, 0.72]} stroke="#94A3B8" tick={{ fontSize: 10 }} tickLine={false} />
                    <ZAxis range={[45, 95]} />
                    <Tooltip content={<PostCalibTooltip />} cursor={{ strokeDasharray: '3 3', stroke: '#64748B' }} />
                    <Scatter name="Mẫu khác" data={postScatterGroups.rest} fill="#475569" isAnimationActive={false} />
                    <Scatter name="Top-3 trước Platt" data={postScatterGroups.preOnly} fill="#F59E0B" isAnimationActive={false} />
                    <Scatter name="Top-3 sau Platt" data={postScatterGroups.selected} fill="#10B981" isAnimationActive={false} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-[10px] text-slate-400">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#10B981]" /> Top-3 sau hiệu chuẩn (gần p̂ = 0,5)
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#F59E0B]" /> Top-3 nếu dùng argmin C(x)
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#475569]" /> 58 mẫu còn lại
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-700/70 text-[11px] text-slate-400">
                      <th className="py-1.5 pr-2">Idx</th>
                      <th className="py-1.5 pr-2">C(x)</th>
                      <th className="py-1.5 pr-2">p̂</th>
                      <th className="py-1.5 pr-2">|p̂ − 0,5|</th>
                      <th className="py-1.5 pr-2">h<sub>b</sub>(p̂)</th>
                      <th className="py-1.5 text-right">Khớp</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono-num">
                    {postSelectedRows.map((row) => {
                      const ok = selectionResult.post_calibration.expected_indices.includes(row.idx)
                      return (
                        <tr key={`post-row-${row.idx}`} className="border-b border-slate-800/70 text-slate-200">
                          <td className="py-1.5 pr-2 font-semibold text-emerald-300">#{row.idx}</td>
                          <td className="py-1.5 pr-2">{Number(row.conf).toFixed(4)}</td>
                          <td className="py-1.5 pr-2">{Number(row.p_hat).toFixed(4)}</td>
                          <td className="py-1.5 pr-2">{Number(row.dist_05).toFixed(4)}</td>
                          <td className="py-1.5 pr-2">{Number(row.h_b).toFixed(4)}</td>
                          <td className="py-1.5 text-right">
                            <span className={ok ? 'text-emerald-300' : 'text-rose-300'}>{ok ? '✓ Khớp' : '✗ Lệch'}</span>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Section 2: Reproducibility Verification */}
      <section data-testid="verify-repro-section" className="glass-card rounded-2xl p-4 sm:p-5 space-y-5">
        <div>
          <h3 className="text-sm font-bold text-slate-100 sm:text-base">
            Tiêu chí 2 · Kiểm chứng tái lập (Thứ tự BatchNorm &amp; CIFAR-100-C Continuous)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Xác minh dự đoán đánh giá luôn được ghi nhận <strong>trước khi</strong> thống kê BatchNorm cập nhật trên batch hiện tại, và đối chiếu 62,71% (BiTTA gốc) / 64,16% (BiTTA-Proposal).
          </p>
        </div>

        {/* 2A. Pre-BN Evaluation Order */}
        <div className="rounded-xl border border-slate-700/70 bg-slate-900/55 p-4 space-y-3">
          <div className="flex flex-col gap-2.5 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-2">
              <h4 className="text-xs font-semibold text-slate-100 sm:text-sm">
                2A. Thứ tự ghi dự đoán trước khi cập nhật BatchNorm
              </h4>
              {preBnResult && (
                <StatusBadge passed={Boolean(preBnResult.passed)} testId="prebn-pass-badge" />
              )}
            </div>

            <button
              type="button"
              data-testid="run-verify-prebn-btn"
              disabled={!normalizedUrl || preBnRunning}
              onClick={handleRunPreBnVerify}
              className="inline-flex shrink-0 cursor-pointer items-center justify-center gap-2 rounded-xl border border-sky-500/45 bg-sky-500/15 px-3.5 py-1.5 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/25 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {preBnRunning ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : preBnRunCount > 0 ? (
                <RefreshCw className="h-3.5 w-3.5" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              {preBnRunCount > 0
                ? 'Kiểm tra lại (Random mới)'
                : 'Kiểm tra thứ tự BatchNorm (Random)'}
            </button>
          </div>

          {preBnResult && (
            <RunMetaChips
              runCount={preBnRunCount}
              corruption={preBnResult.corruption}
              offset={preBnResult.offset}
              seed={preBnResult.seed}
              batches={preBnResult.n_batches}
              images={preBnResult.images_processed}
            />
          )}

          {preBnError && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {preBnError}
            </div>
          )}

          {preBnRunning && !preBnResult ? (
            <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-sky-500/35 bg-slate-950/40 py-8 text-xs text-sky-200">
              <Loader2 className="h-5 w-5 animate-spin text-sky-400" />
              Đang kiểm tra thứ tự BatchNorm trên mini-stream ảnh thật CIFAR-100-C (8 batch)...
            </div>
          ) : !preBnResult ? (
            <div className="rounded-xl border border-dashed border-slate-700/80 bg-slate-950/40 px-4 py-6 text-center text-xs text-slate-400">
              {normalizedUrl
                ? 'Nhấn "Kiểm tra thứ tự BatchNorm (Random)" để kiểm chứng trên 8 batch (512 ảnh) CIFAR-100-C thật rằng evaluation_online luôn chạy trước khi thống kê BatchNorm thay đổi.'
                : 'Tiêu chí 2A chỉ chạy trực tiếp trên Live Backend (không hiển thị bản Offline). Vui lòng kết nối Backend URL từ Google Colab ở thanh trên cùng.'}
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center gap-2 pt-1">
                {(preBnResult.call_order || []).map((step, idx) => {
                  const ok = preBnResult.expected_order?.[idx] === step
                  return (
                    <React.Fragment key={`${step}-${idx}`}>
                      <span
                        className={`rounded-lg border px-2.5 py-1 font-mono-num text-[11px] font-medium ${
                          ok
                            ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
                            : 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                        }`}
                      >
                        {STEP_LABELS[step] || step}
                      </span>
                      {idx < preBnResult.call_order.length - 1 && (
                        <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
                      )}
                    </React.Fragment>
                  )
                })}
              </div>

              <div className="grid grid-cols-1 gap-3 pt-1 sm:grid-cols-3">
                <div className="rounded-xl border border-slate-700/70 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">Số lớp BatchNorm kiểm tra</div>
                  <div className="mt-1 font-mono-num text-lg font-bold text-slate-100">
                    {preBnResult.bn_layers_checked}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-700/70 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">‖ΔBN‖₂ max tại evaluation_online</div>
                  <div className="mt-1 font-mono-num text-lg font-bold text-emerald-300">
                    {Number(preBnResult.bn_delta_at_eval).toFixed(6)}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-700/70 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">‖ΔBN‖₂ TB sau pre_active_sample_selection</div>
                  <div className="mt-1 font-mono-num text-lg font-bold text-sky-300">
                    {Number(preBnResult.bn_delta_after_pre_select).toFixed(4)}
                  </div>
                </div>
              </div>

              {Array.isArray(preBnResult.batches) && preBnResult.batches.length > 0 && (
                <div className="overflow-x-auto pt-1">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-700/70 text-[11px] text-slate-400">
                        <th className="py-1.5 pr-3">Batch</th>
                        <th className="py-1.5 pr-3">Thứ tự 4 bước</th>
                        <th className="py-1.5 pr-3">‖ΔBN‖₂ tại eval</th>
                        <th className="py-1.5 pr-3">‖ΔBN‖₂ sau pre_select</th>
                        <th className="py-1.5 text-right">Kết quả</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono-num">
                      {preBnResult.batches.map((b) => (
                        <tr key={`prebn-b-${b.batch_idx}`} className="border-b border-slate-800/70 text-slate-200">
                          <td className="py-1.5 pr-3 font-medium">#{b.batch_idx}</td>
                          <td className="py-1.5 pr-3">
                            <span className={b.order_ok ? 'text-emerald-300' : 'text-rose-300'}>
                              {b.order_ok ? '✓ Đúng thứ tự' : '✗ Sai thứ tự'}
                            </span>
                          </td>
                          <td className="py-1.5 pr-3 text-emerald-300">
                            {Number(b.bn_delta_at_eval).toFixed(6)}
                          </td>
                          <td className="py-1.5 pr-3 text-sky-300">
                            {Number(b.bn_delta_after_pre_select).toFixed(4)}
                          </td>
                          <td className="py-1.5 text-right">
                            <span className={b.passed ? 'text-emerald-300' : 'text-rose-300'}>
                              {b.passed ? 'ĐẠT' : 'LỖI'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>

        {/* 2B. Tier 1: Authentic Log Verification */}
        <div className="rounded-xl border border-slate-700/70 bg-slate-900/55 p-4 space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h4 className="text-xs font-semibold text-slate-100 sm:text-sm">
                2B · Tầng 1 — Đối chiếu tức thì từ Log gốc (CIFAR-100-C Continuous · 15 nhiễu × 3 seed)
              </h4>
              <p className="text-[11px] text-slate-400">
                Tính trực tiếp từ <code className="text-slate-300">continuous.json</code> trích xuất từ các tệp <code className="text-slate-300">online_eval.json</code> gốc.
              </p>
            </div>
            {logVerification && (
              <StatusBadge
                passed={logVerification.baseMatched && logVerification.propMatched}
                passLabel="Khớp 62,71% & 64,16%"
                failLabel="Chênh lệch"
              />
            )}
          </div>

          {!logVerification ? (
            <div className="py-6 text-center text-xs text-slate-400">Đang tải dữ liệu log gốc CIFAR-100-C...</div>
          ) : (
            <>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-xl border border-sky-500/35 bg-sky-500/10 p-3.5">
                  <div className="text-[11px] font-medium text-sky-300">BiTTA gốc (Log gốc)</div>
                  <div className="mt-1 flex items-baseline gap-2">
                    <span className="font-mono-num text-2xl font-bold text-slate-100">
                      {logVerification.baseMean.toFixed(2)}%
                    </span>
                    <span className="font-mono-num text-xs text-slate-400">± {logVerification.baseStd.toFixed(2)}</span>
                  </div>
                  <div className="mt-1 font-mono-num text-[11px] text-sky-200/90">
                    Mục tiêu: {TARGET_BASELINE.toFixed(2)}% · {logVerification.baseMatched ? '✓ Khớp' : '✗ Lệch'}
                  </div>
                </div>

                <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3.5">
                  <div className="text-[11px] font-medium text-emerald-300">BiTTA-Proposal (Log gốc)</div>
                  <div className="mt-1 flex items-baseline gap-2">
                    <span className="font-mono-num text-2xl font-bold text-slate-100">
                      {logVerification.propMean.toFixed(2)}%
                    </span>
                    <span className="font-mono-num text-xs text-slate-400">± {logVerification.propStd.toFixed(2)}</span>
                  </div>
                  <div className="mt-1 font-mono-num text-[11px] text-emerald-200/90">
                    Mục tiêu: {TARGET_PROPOSAL.toFixed(2)}% · {logVerification.propMatched ? '✓ Khớp' : '✗ Lệch'}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-700/70 bg-slate-950/60 p-3.5">
                  <div className="text-[11px] font-medium text-slate-400">Chênh lệch (Proposal − Gốc)</div>
                  <div className="mt-1 font-mono-num text-2xl font-bold text-emerald-400">
                    {logVerification.delta >= 0 ? '+' : ''}
                    {logVerification.delta.toFixed(2)}%
                  </div>
                  <div className="mt-1 text-[11px] text-slate-400">
                    Trung bình trên 3 seed × 15 loại nhiễu mức 5
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-700/70 text-[11px] text-slate-400">
                      <th className="py-1.5 pr-3">Seed</th>
                      <th className="py-1.5 pr-3">BiTTA gốc (%)</th>
                      <th className="py-1.5 pr-3">BiTTA-Proposal (%)</th>
                      <th className="py-1.5 text-right">Δ (%)</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono-num">
                    {logVerification.seedSummaries.map((s) => (
                      <tr key={`seed-${s.seed}`} className="border-b border-slate-800/70 text-slate-200">
                        <td className="py-1.5 pr-3 font-medium">Seed {s.seed}</td>
                        <td className="py-1.5 pr-3 text-sky-300">{s.baseline.toFixed(2)}%</td>
                        <td className="py-1.5 pr-3 text-emerald-300">{s.proposal.toFixed(2)}%</td>
                        <td className="py-1.5 text-right text-emerald-400">
                          {s.delta >= 0 ? '+' : ''}
                          {s.delta.toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                    <tr className="bg-slate-800/40 font-semibold text-slate-100">
                      <td className="py-2 pr-3">Trung bình ± SD</td>
                      <td className="py-2 pr-3 text-sky-200">
                        {logVerification.baseMean.toFixed(2)}% ± {logVerification.baseStd.toFixed(2)}
                      </td>
                      <td className="py-2 pr-3 text-emerald-200">
                        {logVerification.propMean.toFixed(2)}% ± {logVerification.propStd.toFixed(2)}
                      </td>
                      <td className="py-2 text-right text-emerald-300">
                        {logVerification.delta >= 0 ? '+' : ''}
                        {logVerification.delta.toFixed(2)}%
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <button
                type="button"
                onClick={() => setShowAllCorruptions((v) => !v)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/70 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-700 hover:text-white"
              >
                {showAllCorruptions ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                {showAllCorruptions ? 'Ẩn bảng chi tiết 15 loại nhiễu' : 'Xem bảng chi tiết 15 loại nhiễu'}
              </button>

              {showAllCorruptions && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-700/70 text-[11px] text-slate-400">
                        <th className="py-1.5 pr-3">Loại nhiễu</th>
                        <th className="py-1.5 pr-3">BiTTA gốc (S0/S1/S2)</th>
                        <th className="py-1.5 pr-3">TB Gốc</th>
                        <th className="py-1.5 pr-3">Proposal (S0/S1/S2)</th>
                        <th className="py-1.5 pr-3">TB Proposal</th>
                        <th className="py-1.5 text-right">Δ</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono-num">
                      {logVerification.rows.map((r) => (
                        <tr key={r.id} className="border-b border-slate-800/60 text-slate-300">
                          <td className="py-1.5 pr-3 font-sans text-slate-200">{r.name}</td>
                          <td className="py-1.5 pr-3 text-[11px]">
                            {r.baseSeeds.map((v) => Number(v).toFixed(2)).join(' / ')}
                          </td>
                          <td className="py-1.5 pr-3 text-sky-300">{r.baseMean.toFixed(2)}%</td>
                          <td className="py-1.5 pr-3 text-[11px]">
                            {r.propSeeds.map((v) => Number(v).toFixed(2)).join(' / ')}
                          </td>
                          <td className="py-1.5 pr-3 text-emerald-300">{r.propMean.toFixed(2)}%</td>
                          <td
                            className={`py-1.5 text-right ${
                              r.delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                            }`}
                          >
                            {r.delta >= 0 ? '+' : ''}
                            {r.delta.toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>

        {/* 2B. Tier 2: Live GPU Backend Reproduction */}
        <div className="rounded-xl border border-slate-700/70 bg-slate-900/55 p-4 space-y-3.5">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <h4 className="text-xs font-semibold text-slate-100 sm:text-sm">
                2B · Tầng 2 — Chạy tái lập nền trên GPU Backend (Background Job · 15 nhiễu nối tiếp)
              </h4>
              <p className="text-[11px] text-slate-400">
                Chạy độc lập qua <code className="text-slate-300">/api/jobs/repro</code> (lưu JSON vào Google Drive trên Colab). Mất mạng tạm thời hoặc reload trang <strong>không làm dừng job</strong>.
              </p>
              {reproJobId && (
                <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono-num text-[10px] text-slate-400">
                  <span className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-slate-300">
                    Job: {reproJobId}
                  </span>
                  <span
                    className={`rounded border px-2 py-0.5 font-semibold uppercase ${
                      reproJobStatus === 'running'
                        ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                        : reproJobStatus === 'completed'
                        ? 'border-sky-500/40 bg-sky-500/15 text-sky-300'
                        : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {reproJobStatus}
                  </span>
                  {reproUpdatedAt && (
                    <span>Cập nhật: {new Date(reproUpdatedAt).toLocaleTimeString()}</span>
                  )}
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <select
                value={reproSeedMode}
                disabled={reproRunning}
                onChange={(e) => setReproSeedMode(e.target.value)}
                aria-label="Chọn seed tái lập"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-emerald-400 focus:outline-none"
              >
                <option value="0">Seed 0</option>
                <option value="1">Seed 1</option>
                <option value="2">Seed 2</option>
                <option value="all">Đủ 3 Seed (0, 1, 2)</option>
              </select>

              <select
                value={reproSamples}
                disabled={reproRunning}
                onChange={(e) => setReproSamples(Number(e.target.value))}
                aria-label="Chọn số ảnh mỗi nhiễu"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-emerald-400 focus:outline-none"
              >
                <option value={9984}>9,984 ảnh/nhiễu (Chuẩn đầy đủ)</option>
                <option value={1024}>1,024 ảnh/nhiễu</option>
                <option value={512}>512 ảnh/nhiễu (Nhanh)</option>
              </select>

              {!reproRunning ? (
                <button
                  type="button"
                  data-testid="run-live-repro-btn"
                  disabled={!normalizedUrl}
                  onClick={handleStartRepro}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-emerald-500/45 bg-emerald-500/20 px-3.5 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/30 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  Chạy tái lập Live
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStopRepro}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-rose-500/45 bg-rose-500/20 px-3.5 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/30"
                >
                  <Square className="h-3.5 w-3.5" />
                  Dừng
                </button>
              )}
            </div>
          </div>

          {reproDisconnected && (
            <div
              data-testid="repro-reconnecting-banner"
              className="rounded-lg border border-amber-500/45 bg-amber-500/10 px-3 py-2 text-xs text-amber-200"
            >
              Đang mất kết nối mạng — job vẫn tiếp tục chạy trên GPU Backend, hệ thống đang tự động kết nối lại...
            </div>
          )}

          {reproError && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {reproError}
            </div>
          )}

          {reproProgress && (
            <div className="space-y-2 rounded-xl border border-emerald-500/30 bg-slate-950/60 p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="inline-flex items-center gap-2 font-medium text-emerald-300">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Seed {reproProgress.seed} ({reproProgress.seedIdx}/{reproProgress.totalSeeds}) · {reproProgress.corruption}
                </span>
                <span className="font-mono-num text-slate-300">
                  {reproProgress.processedImages.toLocaleString()} / {reproProgress.totalImages.toLocaleString()} ảnh ({reproProgressPct.toFixed(1)}%)
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-emerald-400 transition-all duration-200"
                  style={{ width: `${reproProgressPct}%` }}
                />
              </div>
              <div className="flex flex-wrap gap-4 font-mono-num text-[11px] text-slate-300">
                <span>
                  BiTTA gốc: <strong className="text-sky-300">{reproProgress.baseline != null ? `${reproProgress.baseline.toFixed(2)}%` : '—'}</strong>
                </span>
                <span>
                  BiTTA-Proposal: <strong className="text-emerald-300">{reproProgress.proposal != null ? `${reproProgress.proposal.toFixed(2)}%` : '—'}</strong>
                </span>
              </div>
            </div>
          )}

          {reproSeedResults.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-700/70 text-[11px] text-slate-400">
                    <th className="py-1.5 pr-3">Seed</th>
                    <th className="py-1.5 pr-3">Số ảnh/nhiễu</th>
                    <th className="py-1.5 pr-3">BiTTA gốc Live</th>
                    <th className="py-1.5 pr-3">Δ vs 62,71%</th>
                    <th className="py-1.5 pr-3">BiTTA-Proposal Live</th>
                    <th className="py-1.5 text-right">Δ vs 64,16%</th>
                  </tr>
                </thead>
                <tbody className="font-mono-num">
                  {reproSeedResults.map((r) => {
                    const dBase = r.baseline != null ? r.baseline - TARGET_BASELINE : null
                    const dProp = r.proposal != null ? r.proposal - TARGET_PROPOSAL : null
                    return (
                      <tr key={`live-repro-${r.seed}`} className="border-b border-slate-800/70 text-slate-200">
                        <td className="py-1.5 pr-3 font-medium">Seed {r.seed}</td>
                        <td className="py-1.5 pr-3">{Number(r.samplesPerCorr).toLocaleString()}</td>
                        <td className="py-1.5 pr-3 text-sky-300">
                          {r.baseline != null ? `${r.baseline.toFixed(2)}%` : '—'}
                        </td>
                        <td className="py-1.5 pr-3">
                          {dBase != null ? `${dBase >= 0 ? '+' : ''}${dBase.toFixed(2)}%` : '—'}
                        </td>
                        <td className="py-1.5 pr-3 text-emerald-300">
                          {r.proposal != null ? `${r.proposal.toFixed(2)}%` : '—'}
                        </td>
                        <td className="py-1.5 text-right">
                          {dProp != null ? `${dProp >= 0 ? '+' : ''}${dProp.toFixed(2)}%` : '—'}
                        </td>
                      </tr>
                    )
                  })}
                  {liveMultiSeedMean && (
                    <tr className="bg-slate-800/40 font-semibold text-slate-100">
                      <td className="py-2 pr-3" colSpan={2}>
                        Trung bình {reproSeedResults.length} seed
                      </td>
                      <td className="py-2 pr-3 text-sky-200">
                        {liveMultiSeedMean.baseline != null ? `${liveMultiSeedMean.baseline.toFixed(2)}%` : '—'}
                      </td>
                      <td className="py-2 pr-3">
                        {liveMultiSeedMean.baseline != null
                          ? `${liveMultiSeedMean.baseline - TARGET_BASELINE >= 0 ? '+' : ''}${(liveMultiSeedMean.baseline - TARGET_BASELINE).toFixed(2)}%`
                          : '—'}
                      </td>
                      <td className="py-2 pr-3 text-emerald-200">
                        {liveMultiSeedMean.proposal != null ? `${liveMultiSeedMean.proposal.toFixed(2)}%` : '—'}
                      </td>
                      <td className="py-2 text-right">
                        {liveMultiSeedMean.proposal != null
                          ? `${liveMultiSeedMean.proposal - TARGET_PROPOSAL >= 0 ? '+' : ''}${(liveMultiSeedMean.proposal - TARGET_PROPOSAL).toFixed(2)}%`
                          : '—'}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-700/70 py-5 text-center text-xs text-slate-400">
              {normalizedUrl
                ? 'Nhấn "Chạy tái lập Live" để chạy 15 loại nhiễu CIFAR-100-C Continuous trên backend GPU.'
                : 'Kết nối Backend URL (ở thanh trên cùng) để bật chế độ chạy tái lập trực tiếp trên GPU.'}
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
