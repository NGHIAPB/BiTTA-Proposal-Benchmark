import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Gauge,
  Loader2,
  Play,
  Radio,
  RefreshCw,
  Server,
  SlidersHorizontal,
  Square,
  Terminal,
  TrendingUp,
  XCircle,
} from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import LiveTerminalDrawer from './LiveTerminalDrawer'
import LiveResultsSummary from './LiveResultsSummary'

const STORAGE_KEY = 'bitta_live_backend_url'
const RUN_HISTORY_KEY = 'bitta_live_run_history_v1'
const MAX_LOGS = 500
const MAX_RUN_HISTORY = 25
const DEFAULT_GIST_ID = ''
const BACKEND_GIST_ID = String(import.meta.env.VITE_BACKEND_GIST_ID || DEFAULT_GIST_ID).trim()
const BACKEND_GIST_FILE = 'live_backend.json'

const ALL_CORRUPTIONS = [
  { id: 'gaussian_noise', short: 'Gauss', name: 'Gaussian Noise' },
  { id: 'shot_noise', short: 'Shot', name: 'Shot Noise' },
  { id: 'impulse_noise', short: 'Impulse', name: 'Impulse Noise' },
  { id: 'defocus_blur', short: 'Defocus', name: 'Defocus Blur' },
  { id: 'glass_blur', short: 'Glass', name: 'Glass Blur' },
  { id: 'motion_blur', short: 'Motion', name: 'Motion Blur' },
  { id: 'zoom_blur', short: 'Zoom', name: 'Zoom Blur' },
  { id: 'snow', short: 'Snow', name: 'Snow' },
  { id: 'frost', short: 'Frost', name: 'Frost' },
  { id: 'fog', short: 'Fog', name: 'Fog' },
  { id: 'brightness', short: 'Bright', name: 'Brightness' },
  { id: 'contrast', short: 'Contrast', name: 'Contrast' },
  { id: 'elastic_transform', short: 'Elastic', name: 'Elastic Transform' },
  { id: 'pixelate', short: 'Pixelate', name: 'Pixelate' },
  { id: 'jpeg_compression', short: 'JPEG', name: 'JPEG Compression' },
]

const DEFAULT_CORRUPTIONS = ['gaussian_noise', 'shot_noise', 'defocus_blur', 'snow']
const SAMPLE_OPTIONS = [128, 256, 512, 1024, 2048]

const LIVE_DATASETS = [
  {
    id: 'cifar100',
    shortName: 'CIFAR-100-C',
    label: 'CIFAR-100-C (100 cls)',
    group: 'benchmark',
    shiftMode: 'corruptions',
    continuousOnly: false,
    defaultSamples: 512,
    hparams: '32×32 · E=3 · lr=1e-4 · dropout=0.3 · MC=4 · restore=0',
    requiresCkpt: true,
    ckptFolder: 'cifar100',
    tooltip: {
      title: 'CIFAR-100-C',
      domainBadge: 'Chuẩn benchmark',
      description:
        'Ảnh vật thể tự nhiên 100 lớp chịu 15 kiểu nhiễu mức 5. Nhiều lớp giúp thể hiện rõ lợi thế chọn mẫu theo entropy nhị phân của BiTTA-Proposal.',
      chips: ['100 lớp', '32×32 px', '15 nhiễu mức 5', 'Continuous & Fully TTA'],
    },
  },
  {
    id: 'tiny_imagenet',
    shortName: 'Tiny-ImageNet-C',
    label: 'Tiny-ImageNet-C (200 cls)',
    group: 'benchmark',
    shiftMode: 'corruptions',
    continuousOnly: false,
    defaultSamples: 256,
    hparams: '224×224 · E=5 · lr=5e-5 · dropout=0.1 · MC=2 · restore=0.01',
    requiresCkpt: true,
    ckptFolder: 'tiny-imagenet',
    tooltip: {
      title: 'Tiny-ImageNet-C',
      domainBadge: 'Chuẩn benchmark',
      description:
        'Tập con 200 lớp của ImageNet với 15 kiểu nhiễu mức 5. Độ khó cao hơn CIFAR-100-C, phù hợp kiểm chứng thích nghi liên tục trên bài toán nhiều lớp.',
      chips: ['200 lớp', '224×224 px', '15 nhiễu mức 5', 'Continuous & Fully TTA'],
    },
  },
  {
    id: 'imagenet_c',
    shortName: 'ImageNet-C',
    label: 'ImageNet-C (1,000 cls)',
    group: 'benchmark',
    shiftMode: 'corruptions',
    continuousOnly: false,
    defaultSamples: 256,
    hparams: '224×224 · E=5 · lr=5e-5 · dropout=0.1 · MC=2 · restore=0.01 (torchvision IMAGENET1K_V1)',
    requiresCkpt: false,
    ckptFolder: null,
    tooltip: {
      title: 'ImageNet-C',
      domainBadge: 'Chuẩn quy mô lớn',
      description:
        'Bộ chuẩn 1.000 lớp dùng trực tiếp trọng số ResNet-18 tiền huấn luyện (không cần checkpoint riêng), đánh giá khả năng thích nghi ở quy mô lớp lớn.',
      chips: ['1.000 lớp', '224×224 px', '15 nhiễu mức 5', 'Continuous & Fully TTA'],
    },
  },
  {
    id: 'food101',
    shortName: 'Food-101',
    label: 'Food-101 (101 cls)',
    group: 'application',
    shiftMode: 'corruptions',
    continuousOnly: true,
    defaultSamples: 256,
    hparams: '224×224 · Continuous Only · E=5 · lr=5e-5 · dropout=0.1 · MC=2 (ethz/food101)',
    requiresCkpt: true,
    ckptFolder: 'food101',
    tooltip: {
      title: 'Food-101',
      domainBadge: 'Ứng dụng · Ẩm thực',
      description:
        'Phân loại 101 món ăn thực tế ngoài benchmark khoá luận với độ tương đồng hình ảnh cao giữa các món, kiểm chứng tính tổng quát của phương pháp.',
      chips: ['101 lớp', '224×224 px', 'Nhiễu tổng hợp', 'Chỉ Continuous'],
    },
  },
  {
    id: 'resisc45',
    shortName: 'RESISC45',
    label: 'RESISC45 Satellite (45 cls)',
    group: 'application',
    shiftMode: 'corruptions',
    continuousOnly: true,
    defaultSamples: 256,
    hparams: '224×224 · Continuous Only · E=5 · lr=5e-5 · dropout=0.1 · MC=2 (timm/resisc45)',
    requiresCkpt: true,
    ckptFolder: 'resisc45',
    tooltip: {
      title: 'RESISC45 Satellite',
      domainBadge: 'Ứng dụng · Viễn thám',
      description:
        'Ảnh vệ tinh và viễn thám 45 loại địa hình/công trình có góc nhìn từ trên cao, rất khác biệt về phân phối so với ảnh tự nhiên thông thường.',
      chips: ['45 lớp', '224×224 px', 'Nhiễu tổng hợp', 'Chỉ Continuous'],
    },
  },
  {
    id: 'plantdoc',
    shortName: 'PlantDoc (Natural)',
    label: 'PlantVillage → PlantDoc (28 cls)',
    group: 'application',
    shiftMode: 'natural',
    continuousOnly: true,
    defaultSamples: 512,
    hparams: '224×224 · Continuous Only · Natural Lab → Field Shift · E=5 · lr=5e-5 · dropout=0.1 · MC=2',
    requiresCkpt: true,
    ckptFolder: 'plantvillage',
    tooltip: {
      title: 'PlantVillage → PlantDoc',
      domainBadge: 'Ứng dụng · Nông nghiệp',
      description:
        'Dịch chuyển miền tự nhiên từ ảnh lá bệnh chụp phòng thí nghiệm sang ảnh ngoài thực địa (28 lớp khớp), không dùng nhiễu nhân tạo.',
      chips: ['28 lớp khớp', '224×224 px', 'Dịch chuyển tự nhiên', 'Chỉ Continuous'],
    },
  },
  {
    id: 'pathmnist',
    shortName: 'PathMNIST',
    label: 'PathMNIST Medical (9 cls)',
    group: 'application',
    shiftMode: 'corruptions',
    continuousOnly: true,
    defaultSamples: 256,
    hparams: '224×224 · Continuous Only · E=5 · lr=5e-5 · dropout=0.1 · MC=2 (danjacobellis/pathmnist_224)',
    requiresCkpt: true,
    ckptFolder: 'pathmnist',
    tooltip: {
      title: 'PathMNIST Medical',
      domainBadge: 'Ứng dụng · Y tế',
      description:
        'Ảnh mô bệnh học ung thư đại trực tràng gồm 9 loại mô (MedMNIST), kiểm chứng khả năng thích nghi thời điểm kiểm thử trong miền y sinh.',
      chips: ['9 lớp mô bệnh học', '224×224 px', 'Nhiễu tổng hợp', 'Chỉ Continuous'],
    },
  },
  {
    id: 'stanford_cars',
    shortName: 'Stanford Cars',
    label: 'Stanford Cars (196 cls)',
    group: 'application',
    shiftMode: 'corruptions',
    continuousOnly: true,
    defaultSamples: 256,
    hparams: '224×224 · Continuous Only · E=5 · lr=5e-5 · dropout=0.1 · MC=2 (tanganke/stanford_cars)',
    requiresCkpt: true,
    ckptFolder: 'stanford_cars',
    tooltip: {
      title: 'Stanford Cars',
      domainBadge: 'Ứng dụng · Fine-Grained',
      description:
        'Phân loại chi tiết 196 dòng xe ô tô theo hãng, mẫu và năm sản xuất — bài toán phân biệt tinh (fine-grained) có độ nhiễu biên lớp cao.',
      chips: ['196 lớp fine-grained', '224×224 px', 'Nhiễu tổng hợp', 'Chỉ Continuous'],
    },
  },
]

function normalizeBaseUrl(raw) {
  return String(raw || '').trim().replace(/\/+$/, '')
}

function formatDomainLabel(corrId) {
  const cMeta = ALL_CORRUPTIONS.find((c) => c.id === corrId)
  if (cMeta) return { name: cMeta.name, short: cMeta.short }
  if (corrId === 'field_natural') return { name: 'Field (Natural)', short: 'Field' }
  return { name: String(corrId || 'unknown'), short: String(corrId || 'unknown') }
}

function loadRunHistory() {
  try {
    const raw = localStorage.getItem(RUN_HISTORY_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function buildDomainRows(activeRun) {
  if (!activeRun) return []
  return activeRun.domainOrder.map((domainId) => {
    const d = activeRun.domainMap.get(domainId)
    const propDom = d.batches > 0 && d.propCount > 0 ? d.propSum / d.propCount : null
    const baseDom = d.batches > 0 && d.baseCount > 0 ? d.baseSum / d.baseCount : null
    return {
      domainId,
      domainName: d.domainName,
      batches: d.batches,
      images: d.images,
      proposalDomainAcc: propDom != null ? Number(propDom.toFixed(2)) : null,
      baselineDomainAcc: baseDom != null ? Number(baseDom.toFixed(2)) : null,
      deltaDomain: propDom != null && baseDom != null ? Number((propDom - baseDom).toFixed(2)) : null,
      proposalCumAcc: d.propCum != null ? Number(d.propCum.toFixed(2)) : null,
      baselineCumAcc: d.baseCum != null ? Number(d.baseCum.toFixed(2)) : null,
      deltaCum: d.propCum != null && d.baseCum != null ? Number((d.propCum - d.baseCum).toFixed(2)) : null,
    }
  })
}

function snapshotActiveRun(activeRun, inProgress) {
  if (!activeRun) return null
  return {
    id: activeRun.id,
    timestamp: activeRun.timestamp,
    datasetId: activeRun.datasetId,
    datasetName: activeRun.datasetName,
    setting: activeRun.setting,
    seed: activeRun.seed,
    device: activeRun.device,
    totalImages: activeRun.totalImages,
    elapsedS: activeRun.elapsedS,
    proposalFinal: activeRun.proposalFinal,
    baselineFinal: activeRun.baselineFinal,
    deltaFinal: activeRun.deltaFinal,
    inProgress,
    domains: buildDomainRows(activeRun),
  }
}

function LiveTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null
  const row = payload[0].payload
  const delta =
    row.proposalCum != null && row.baselineCum != null ? row.proposalCum - row.baselineCum : null

  return (
    <div className="glass-card min-w-[220px] rounded-xl p-3 text-xs shadow-2xl">
      <div className="mb-2 flex items-center justify-between gap-3 border-b border-slate-700/70 pb-1.5">
        <span className="font-semibold text-slate-100">{row.corruption}</span>
        <span className="font-mono-num text-[11px] text-slate-400">Batch #{row.batch}</span>
      </div>
      <div className="space-y-1">
        {row.proposalCum != null && (
          <div className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 font-semibold text-emerald-300">
              <span className="inline-block h-2 w-2 rounded-full bg-[#10B981]" />
              BiTTA-Proposal
            </span>
            <span className="font-mono-num font-semibold text-slate-100">
              {row.proposalCum.toFixed(2)}%
            </span>
          </div>
        )}
        {row.baselineCum != null && (
          <div className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-sky-300">
              <span className="inline-block h-2 w-2 rounded-full bg-[#38BDF8]" />
              BiTTA (Original)
            </span>
            <span className="font-mono-num font-semibold text-slate-100">
              {row.baselineCum.toFixed(2)}%
            </span>
          </div>
        )}
      </div>
      {delta != null && (
        <div className="mt-2 flex items-center justify-between border-t border-slate-700/70 pt-1.5">
          <span className="text-slate-400">Live Δ</span>
          <span
            className={`font-mono-num font-bold ${
              delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {delta >= 0 ? '+' : ''}
            {delta.toFixed(2)}%
          </span>
        </div>
      )}
    </div>
  )
}

export default function LiveView({ backendGate }) {
  const hasMagicBackendRef = useRef((() => {
    try {
      return Boolean(new URLSearchParams(window.location.search).get('backend'))
    } catch {
      return false
    }
  })())
  const syncedGateUrlRef = useRef('')

  const [backendUrl, setBackendUrl] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_KEY) || ''
    } catch {
      return ''
    }
  })
  const [healthStatus, setHealthStatus] = useState({ state: 'idle', data: null, error: null })
  const [detectStatus, setDetectStatus] = useState('idle') // idle | detecting
  const [showGuide, setShowGuide] = useState(false)

  const [dataset, setDataset] = useState('cifar100')
  const [selectedCorruptions, setSelectedCorruptions] = useState(DEFAULT_CORRUPTIONS)
  const [samplesPerCorruption, setSamplesPerCorruption] = useState(512)
  const [resetPerCorruption, setResetPerCorruption] = useState(false)
  const [seed, setSeed] = useState(0)

  const [streamState, setStreamState] = useState('idle') // idle | connecting | streaming | done | error
  const [streamError, setStreamError] = useState(null)
  const [meta, setMeta] = useState(null)
  const [history, setHistory] = useState([])
  const [latestBatch, setLatestBatch] = useState(null)
  const [doneSummary, setDoneSummary] = useState(null)

  const [logs, setLogs] = useState([])
  const [terminalOpen, setTerminalOpen] = useState(false)
  const [unreadLogCount, setUnreadLogCount] = useState(0)
  const [livePhase, setLivePhase] = useState(null)
  const [phaseElapsedSec, setPhaseElapsedSec] = useState(0)
  const [runHistory, setRunHistory] = useState(() => loadRunHistory())
  const [selectedRunId, setSelectedRunId] = useState(null)
  const [activeRunPreview, setActiveRunPreview] = useState(null)
  const [hoveredDataset, setHoveredDataset] = useState(null)

  const eventSourceRef = useRef(null)
  const logIdRef = useRef(0)
  const terminalOpenRef = useRef(false)
  const activeRunRef = useRef(null)

  function showDatasetTooltip(ds, element) {
    if (!ds?.tooltip || !element) return
    const rect = element.getBoundingClientRect()
    const viewportW = typeof window !== 'undefined' ? window.innerWidth : 1024
    const halfWidth = Math.min(165, (viewportW - 24) / 2)
    const rawCenterX = rect.left + rect.width / 2
    const clampedX = Math.max(halfWidth + 12, Math.min(viewportW - halfWidth - 12, rawCenterX))
    const arrowOffset = Math.max(
      -halfWidth + 18,
      Math.min(halfWidth - 18, rawCenterX - clampedX)
    )
    setHoveredDataset({
      ds,
      clampedX,
      topY: rect.top,
      arrowOffset,
    })
  }

  function hideDatasetTooltip() {
    setHoveredDataset(null)
  }

  useEffect(() => {
    if (!hoveredDataset) return
    const dismiss = () => setHoveredDataset(null)
    const onKeyDown = (e) => {
      if (e.key === 'Escape') dismiss()
    }
    window.addEventListener('scroll', dismiss, true)
    window.addEventListener('resize', dismiss)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('scroll', dismiss, true)
      window.removeEventListener('resize', dismiss)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [hoveredDataset])

  useEffect(() => {
    terminalOpenRef.current = terminalOpen
    if (terminalOpen) {
      setUnreadLogCount(0)
    }
  }, [terminalOpen])

  useEffect(() => {
    try {
      localStorage.setItem(RUN_HISTORY_KEY, JSON.stringify(runHistory))
    } catch {
      // Ignore storage quota errors
    }
  }, [runHistory])

  useEffect(() => {
    const running = streamState === 'connecting' || streamState === 'streaming'
    if (!running) {
      setPhaseElapsedSec(0)
      return
    }
    const timer = setInterval(() => {
      setPhaseElapsedSec((s) => s + 1)
    }, 1000)
    return () => clearInterval(timer)
  }, [streamState])

  function appendLog(level, phase, message, ts) {
    const entry = {
      id: ++logIdRef.current,
      ts: ts || new Date().toISOString(),
      level: level || 'info',
      phase: phase || 'client',
      message: String(message || ''),
    }
    setLogs((prev) => {
      const next = [...prev, entry]
      return next.length > MAX_LOGS ? next.slice(next.length - MAX_LOGS) : next
    })
    if (!terminalOpenRef.current) {
      setUnreadLogCount((c) => c + 1)
    }
  }

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, backendUrl)
    } catch {
      // Ignore storage quota errors
    }
  }, [backendUrl])

  useEffect(() => {
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close()
        eventSourceRef.current = null
      }
    }
  }, [])

  const normalizedUrl = useMemo(() => normalizeBaseUrl(backendUrl), [backendUrl])

  const domainBoundaries = useMemo(() => {
    const boundaries = []
    for (let i = 1; i < history.length; i++) {
      if (history[i].corruption !== history[i - 1].corruption) {
        boundaries.push({ batch: history[i].batch, label: history[i].corruptionShort })
      }
    }
    return boundaries
  }, [history])

  async function checkHealthForUrl(targetUrl) {
    const cleanUrl = normalizeBaseUrl(targetUrl)
    if (!cleanUrl) {
      setHealthStatus({
        state: 'error',
        data: null,
        error: 'Enter a Colab Tunnel URL or http://127.0.0.1:8000 first.',
      })
      appendLog('err', 'health', 'Check Health aborted: Backend URL is empty.')
      return
    }
    setHealthStatus({ state: 'checking', data: null, error: null })
    appendLog('info', 'health', `Checking backend health at ${cleanUrl}/api/health ...`)
    try {
      const res = await fetch(`${cleanUrl}/api/health`)
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`)
      }
      const json = await res.json()
      setHealthStatus({ state: 'connected', data: json, error: null })
      appendLog(
        'ok',
        'health',
        `Connected: ${json.gpu_name || json.device || 'ready'} (status=${json.status || 'ok'})`
      )
    } catch (err) {
      const msg = err.message || 'Connection failed'
      setHealthStatus({ state: 'error', data: null, error: msg })
      appendLog('err', 'health', `Health check failed: ${msg}`)
    }
  }

  async function handleCheckHealth() {
    await checkHealthForUrl(normalizedUrl)
  }

  async function handleAutoDetect(gistIdOverride) {
    const gid = String(gistIdOverride ?? BACKEND_GIST_ID).trim()
    if (!gid) {
      const msg = 'Auto-detect requires VITE_BACKEND_GIST_ID (or use a Magic Link ?tab=live&backend=...).'
      setHealthStatus({
        state: 'error',
        data: null,
        error: msg,
      })
      appendLog('err', 'gist', msg)
      return
    }
    setDetectStatus('detecting')
    setHealthStatus({ state: 'checking', data: null, error: null })
    appendLog('load', 'gist', `Auto-detecting backend URL from GitHub Gist (${gid})...`)
    try {
      const res = await fetch(`https://api.github.com/gists/${encodeURIComponent(gid)}`, {
        cache: 'no-store',
        headers: { Accept: 'application/vnd.github+json' },
      })
      if (!res.ok) {
        throw new Error(`GitHub Gist HTTP ${res.status}`)
      }
      const data = await res.json()
      const fileContent = data?.files?.[BACKEND_GIST_FILE]?.content
      if (!fileContent) {
        throw new Error(`Missing ${BACKEND_GIST_FILE} in Gist`)
      }
      const parsed = JSON.parse(fileContent)
      const detectedUrl = normalizeBaseUrl(parsed?.backend_url)
      if (!detectedUrl) {
        throw new Error('Gist does not contain a valid backend_url')
      }
      setBackendUrl(detectedUrl)
      appendLog('ok', 'gist', `Detected backend URL from Gist: ${detectedUrl}`)
      await checkHealthForUrl(detectedUrl)
    } catch (err) {
      const msg = err.message || 'Auto-detect failed'
      setHealthStatus({
        state: 'error',
        data: null,
        error: msg,
      })
      appendLog('err', 'gist', `Auto-detect failed: ${msg}`)
    } finally {
      setDetectStatus('idle')
    }
  }

  useEffect(() => {
    let params
    try {
      params = new URLSearchParams(window.location.search)
    } catch {
      params = null
    }
    const magicBackend = params?.get('backend')
    const gistParam = params?.get('gist')

    if (magicBackend) {
      const cleanUrl = normalizeBaseUrl(magicBackend)
      try {
        window.history.replaceState({}, '', window.location.pathname)
      } catch {
        // Ignore history API restrictions
      }
      if (cleanUrl) {
        setBackendUrl(cleanUrl)
        checkHealthForUrl(cleanUrl)
      }
      return
    }

    const resolvedGistId = String(gistParam || BACKEND_GIST_ID).trim()
    if (resolvedGistId && !backendGate?.configured) {
      if (gistParam) {
        try {
          window.history.replaceState({}, '', window.location.pathname)
        } catch {
          // Ignore history API restrictions
        }
      }
      handleAutoDetect(resolvedGistId)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!backendGate?.online || !backendGate?.backendUrl) return
    const cleanUrl = normalizeBaseUrl(backendGate.backendUrl)
    if (!cleanUrl || syncedGateUrlRef.current === cleanUrl) return
    syncedGateUrlRef.current = cleanUrl
    setBackendUrl(cleanUrl)
    setHealthStatus({
      state: 'connected',
      data: backendGate.health || null,
      error: null,
    })
    appendLog(
      'ok',
      'health',
      `Backend online automatically: ${cleanUrl} (${backendGate.health?.gpu_name || backendGate.health?.device || 'ready'})`
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendGate?.online, backendGate?.backendUrl, backendGate?.health])

  function toggleCorruption(id) {
    setSelectedCorruptions((prev) => {
      if (prev.includes(id)) {
        return prev.length > 1 ? prev.filter((c) => c !== id) : prev
      }
      return [...prev, id]
    })
  }

  function applyPreset(nSamples) {
    setSelectedCorruptions(DEFAULT_CORRUPTIONS)
    setSamplesPerCorruption(nSamples)
  }

  function handleStopStream(silent = false) {
    const hadActive = Boolean(eventSourceRef.current)
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
      eventSourceRef.current = null
    }
    setStreamState((prev) => (prev === 'streaming' || prev === 'connecting' ? 'idle' : prev))
    if (!silent && hadActive) {
      setLivePhase({ phase: 'stopped', message: 'Stream stopped by user.' })
      appendLog('info', 'stop', 'Live stream stopped by user.')
    }
  }

  function handleSelectDataset(ds) {
    setDataset(ds.id)
    setSamplesPerCorruption(ds.defaultSamples)
    if (ds.continuousOnly) {
      setResetPerCorruption(false)
    }
    if (ds.shiftMode !== 'natural' && selectedCorruptions.length === 0) {
      setSelectedCorruptions(DEFAULT_CORRUPTIONS)
    }
  }

  function handleStartStream() {
    if (!normalizedUrl) {
      const msg = 'Please enter and verify a Backend URL before starting a live run.'
      setStreamError(msg)
      setStreamState('error')
      appendLog('err', 'connect', msg)
      return
    }
    handleStopStream(true)

    setStreamError(null)
    setMeta(null)
    setHistory([])
    setLatestBatch(null)
    setDoneSummary(null)
    setActiveRunPreview(null)
    setPhaseElapsedSec(0)
    setStreamState('connecting')

    const activeDsMeta = LIVE_DATASETS.find((d) => d.id === dataset) || LIVE_DATASETS[0]
    const isNatural = activeDsMeta.shiftMode === 'natural'
    const domains = isNatural ? ['field_natural'] : selectedCorruptions
    const settingLabel = activeDsMeta.continuousOnly || !resetPerCorruption ? 'Continuous Shift' : 'Fully TTA'

    const runId = `run_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`
    activeRunRef.current = {
      id: runId,
      timestamp: new Date().toISOString(),
      datasetId: dataset,
      datasetName: activeDsMeta.shortName,
      setting: settingLabel,
      seed,
      device: healthStatus.data?.gpu_name || healthStatus.data?.device || 'Connected',
      batchSize: 64,
      totalImages: 0,
      elapsedS: 0,
      proposalFinal: null,
      baselineFinal: null,
      deltaFinal: null,
      domainMap: new Map(),
      domainOrder: [],
    }
    setSelectedRunId(runId)

    const connectMsg = `Connecting to SSE stream: ${activeDsMeta.shortName} | ${settingLabel} | seed=${seed} | domains=${domains.length} | ${samplesPerCorruption} imgs/domain`
    setLivePhase({ phase: 'connect', message: connectMsg })
    appendLog('info', 'connect', connectMsg)

    const params = new URLSearchParams({
      dataset,
      corruptions: domains.join(','),
      samples_per_corruption: String(samplesPerCorruption),
      methods: 'bitta_proposal,bitta_baseline',
      seed: String(seed),
      reset_per_corruption: String(activeDsMeta.continuousOnly ? false : resetPerCorruption),
    })

    const es = new EventSource(`${normalizedUrl}/api/live/stream?${params.toString()}`)
    eventSourceRef.current = es

    es.addEventListener('log', (ev) => {
      try {
        const payload = JSON.parse(ev.data)
        appendLog(payload.level || 'info', payload.phase || 'backend', payload.message || '', payload.ts)
        if (payload.message) {
          setLivePhase({ phase: payload.phase || 'backend', message: payload.message })
        }
      } catch {
        // Ignore malformed log events
      }
    })

    es.addEventListener('meta', (ev) => {
      const payload = JSON.parse(ev.data)
      setMeta(payload)
      setStreamState('streaming')
      if (activeRunRef.current) {
        activeRunRef.current.datasetName = payload.dataset_name || activeRunRef.current.datasetName
        activeRunRef.current.setting = payload.setting || activeRunRef.current.setting
        activeRunRef.current.seed = payload.seed != null ? payload.seed : activeRunRef.current.seed
        activeRunRef.current.device = payload.gpu_name || payload.device || activeRunRef.current.device
        activeRunRef.current.batchSize = payload.batch_size || 64
      }
      setLivePhase({
        phase: 'data',
        message: `Metadata received (${payload.total_images} imgs, ${payload.total_batches} batches). Preparing first domain...`,
      })
    })

    es.addEventListener('batch', (ev) => {
      const payload = JSON.parse(ev.data)
      const prop = payload.metrics?.bitta_proposal
      const base = payload.metrics?.bitta_baseline
      const { name: domainName, short: domainShort } = formatDomainLabel(payload.corruption)

      setLatestBatch(payload)
      setStreamState('streaming')
      setLivePhase({
        phase: 'adapt',
        message: `Adapting batch ${payload.batch_idx + 1}/${payload.total_batches} · ${domainName}`,
      })
      setHistory((prev) => [
        ...prev,
        {
          batch: payload.batch_idx + 1,
          corruption: domainName,
          corruptionShort: domainShort,
          proposalCum: prop ? prop.cum_acc : null,
          baselineCum: base ? base.cum_acc : null,
          proposalBatch: prop ? prop.batch_acc : null,
          baselineBatch: base ? base.batch_acc : null,
        },
      ])

      const cur = activeRunRef.current
      if (cur) {
        const domainId = payload.corruption
        let dom = cur.domainMap.get(domainId)
        if (!dom) {
          dom = {
            domainId,
            domainName,
            batches: 0,
            images: 0,
            propSum: 0,
            propCount: 0,
            baseSum: 0,
            baseCount: 0,
            propCum: null,
            baseCum: null,
          }
          cur.domainMap.set(domainId, dom)
          cur.domainOrder.push(domainId)
        }
        dom.batches += 1
        dom.images = dom.batches * (cur.batchSize || 64)
        if (prop?.batch_acc != null) {
          dom.propSum += prop.batch_acc
          dom.propCount += 1
        }
        if (base?.batch_acc != null) {
          dom.baseSum += base.batch_acc
          dom.baseCount += 1
        }
        if (prop?.cum_acc != null) dom.propCum = prop.cum_acc
        if (base?.cum_acc != null) dom.baseCum = base.cum_acc

        cur.totalImages = payload.images_processed || cur.totalImages
        cur.elapsedS = payload.elapsed_s != null ? payload.elapsed_s : cur.elapsedS
        if (prop?.cum_acc != null) cur.proposalFinal = prop.cum_acc
        if (base?.cum_acc != null) cur.baselineFinal = base.cum_acc
        cur.deltaFinal =
          cur.proposalFinal != null && cur.baselineFinal != null
            ? Number((cur.proposalFinal - cur.baselineFinal).toFixed(2))
            : null
        setActiveRunPreview(snapshotActiveRun(cur, true))
      }
    })

    es.addEventListener('done', (ev) => {
      const payload = JSON.parse(ev.data)
      setDoneSummary(payload)
      setStreamState('done')
      setLivePhase({ phase: 'done', message: `Completed in ${payload.elapsed_s}s` })

      const cur = activeRunRef.current
      if (cur) {
        if (payload.total_images != null) cur.totalImages = payload.total_images
        if (payload.elapsed_s != null) cur.elapsedS = payload.elapsed_s
        if (payload.final_cum_acc?.bitta_proposal != null) {
          cur.proposalFinal = payload.final_cum_acc.bitta_proposal
        }
        if (payload.final_cum_acc?.bitta_baseline != null) {
          cur.baselineFinal = payload.final_cum_acc.bitta_baseline
        }
        cur.deltaFinal =
          cur.proposalFinal != null && cur.baselineFinal != null
            ? Number((cur.proposalFinal - cur.baselineFinal).toFixed(2))
            : null
        const finalized = snapshotActiveRun(cur, false)
        setRunHistory((prev) => [finalized, ...prev].slice(0, MAX_RUN_HISTORY))
        setSelectedRunId(finalized.id)
        setActiveRunPreview(null)
        activeRunRef.current = null
      }

      es.close()
      eventSourceRef.current = null
    })

    es.addEventListener('error', (ev) => {
      if (ev.data) {
        let msg = 'Backend stream reported an error.'
        try {
          const payload = JSON.parse(ev.data)
          msg = payload.message || msg
        } catch {
          // Keep default message
        }
        setStreamError(msg)
        setStreamState('error')
        setLivePhase({ phase: 'error', message: msg })
        appendLog('err', 'error', msg)
        es.close()
        eventSourceRef.current = null
      } else if (es.readyState === EventSource.CLOSED) {
        setStreamState((prev) => (prev === 'done' ? 'done' : 'idle'))
      } else {
        const msg = 'SSE connection interrupted. Check that the Colab tunnel is still running.'
        setStreamError(msg)
        setStreamState('error')
        setLivePhase({ phase: 'error', message: msg })
        appendLog('err', 'error', msg)
        es.close()
        eventSourceRef.current = null
      }
    })
  }

  const activeDsMeta = LIVE_DATASETS.find((d) => d.id === dataset) || LIVE_DATASETS[0]
  const isNaturalDataset = activeDsMeta.shiftMode === 'natural'
  const isContinuousOnly = Boolean(activeDsMeta.continuousOnly)
  const totalDomainsSelected = isNaturalDataset ? 1 : selectedCorruptions.length
  const propMetric = latestBatch?.metrics?.bitta_proposal || null
  const baseMetric = latestBatch?.metrics?.bitta_baseline || null
  const liveDelta =
    propMetric && baseMetric ? propMetric.cum_acc - baseMetric.cum_acc : null
  const totalImagesTarget =
    meta?.total_images || totalDomainsSelected * samplesPerCorruption
  const processedImages = latestBatch?.images_processed || 0
  const progressPct =
    totalImagesTarget > 0 ? Math.min(100, (processedImages / totalImagesTarget) * 100) : 0
  const isRunning = streamState === 'connecting' || streamState === 'streaming'

  const deviceLabel =
    meta?.gpu_name ||
    healthStatus.data?.gpu_name ||
    meta?.device ||
    healthStatus.data?.device ||
    'Not connected'

  const isWaitingForBackend =
    Boolean(backendGate?.configured) && !backendGate?.online && !hasMagicBackendRef.current

  if (isWaitingForBackend) {
    return (
      <section
        data-testid="live-backend-waiting"
        className="glass-card mx-auto flex min-h-[420px] max-w-2xl flex-col items-center justify-center gap-5 rounded-2xl p-8 text-center sm:p-12"
      >
        <h2 className="text-lg font-semibold tracking-tight text-slate-100 sm:text-xl">
          Vui lòng đợi backend khởi động
        </h2>
        <Loader2 className="h-12 w-12 animate-spin text-emerald-400" aria-label="Loading backend" />
      </section>
    )
  }

  return (
    <div className={`space-y-5 transition-[padding] duration-200 ${terminalOpen ? 'pb-[290px]' : ''}`}>
      {/* Backend Connection Bar */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-2.5">
            <Server className="h-5 w-5 text-emerald-400" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100 sm:text-base">
                Real-Time GPU Backend Connection (FastAPI + SSE)
              </h2>
              <p className="text-xs text-slate-400">
                Stream live PyTorch adaptation batches from Google Colab GPU or a local Uvicorn server.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {healthStatus.state === 'connected' && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono-num text-xs font-medium text-emerald-300">
                <Cpu className="h-3.5 w-3.5" />
                {healthStatus.data?.gpu_name || healthStatus.data?.device || 'Connected'}
              </span>
            )}
            {healthStatus.state === 'error' && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/15 px-3 py-1 text-xs font-medium text-rose-300">
                <AlertCircle className="h-3.5 w-3.5" />
                {healthStatus.error}
              </span>
            )}
            <button
              type="button"
              onClick={() => setShowGuide((v) => !v)}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/70 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-700 hover:text-white"
            >
              <Terminal className="h-3.5 w-3.5 text-sky-400" />
              How to launch Colab GPU backend
              {showGuide ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>

        <div className="mt-3 flex flex-col gap-2.5 sm:flex-row sm:items-center">
          <label htmlFor="live-backend-url" className="sr-only">
            Backend URL
          </label>
          <input
            id="live-backend-url"
            type="url"
            value={backendUrl}
            onChange={(e) => setBackendUrl(e.target.value)}
            placeholder="https://xxxx.trycloudflare.com"
            className="w-full rounded-xl border border-slate-700 bg-slate-900/80 px-3.5 py-2 font-mono-num text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-400 focus:outline-none sm:text-sm"
          />
          <button
            type="button"
            onClick={() => handleAutoDetect()}
            disabled={detectStatus === 'detecting'}
            className="inline-flex shrink-0 cursor-pointer items-center justify-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50 sm:text-sm"
          >
            <RefreshCw className={`h-4 w-4 ${detectStatus === 'detecting' ? 'animate-spin' : ''}`} />
            {detectStatus === 'detecting' ? 'Detecting...' : 'Auto-Detect'}
          </button>
          <button
            type="button"
            onClick={handleCheckHealth}
            disabled={healthStatus.state === 'checking'}
            className="inline-flex shrink-0 cursor-pointer items-center justify-center gap-2 rounded-xl border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/25 disabled:opacity-50 sm:text-sm"
          >
            <Activity className="h-4 w-4" />
            {healthStatus.state === 'checking' ? 'Checking...' : 'Check Health'}
          </button>
        </div>

        {showGuide && (
          <div className="mt-3 rounded-xl border border-slate-700/70 bg-slate-950/60 p-3.5 text-xs text-slate-300 space-y-1.5">
            <p className="font-semibold text-slate-100">
              Option A — Google Colab L4 GPU (Recommended):
            </p>
            <ol className="list-decimal pl-5 space-y-1 text-slate-300">
              <li>
                Open{' '}
                <code className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">
                  demo/colab/BiTTA_Live_GPU_Backend.ipynb
                </code>{' '}
                in Google Colab with GPU runtime (<code className="text-sky-300">L4 GPU</code>).
              </li>
              <li>Run Cells 1–3 to start Uvicorn and Cloudflare Tunnel.</li>
              <li>
                <strong>Auto-sync (recommended):</strong> add <code className="text-sky-300">GH_GIST_TOKEN</code> &amp;{' '}
                <code className="text-sky-300">GH_GIST_ID</code> to Colab Secrets so Cell 3 publishes{' '}
                <code className="text-emerald-300">live_backend.json</code> automatically, and set{' '}
                <code className="text-sky-300">VITE_BACKEND_GIST_ID</code> on Vercel. Or open the printed{' '}
                <strong>Magic Link</strong> (<code className="text-emerald-300">?tab=live&amp;backend=...</code>).
              </li>
            </ol>
            <p className="pt-1 font-semibold text-slate-100">Option B — Local Machine:</p>
            <p className="font-mono-num text-[11px] text-slate-400">
              uvicorn demo.backend.app:app --host 127.0.0.1 --port 8000
            </p>
          </div>
        )}
      </section>

      {/* Stream Configuration */}
      <section className="glass-card rounded-2xl p-4 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">Live Stream Configuration</h3>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => applyPreset(512)}
              disabled={isRunning}
              className="cursor-pointer rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20 disabled:opacity-50"
            >
              Quick 2,048 imgs
            </button>
            <button
              type="button"
              onClick={() => applyPreset(128)}
              disabled={isRunning}
              className="cursor-pointer rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-xs font-medium text-sky-300 transition hover:bg-sky-500/20 disabled:opacity-50"
            >
              Fast 512 imgs
            </button>
          </div>
        </div>

        {/* Dataset selector */}
        <div className="space-y-2.5 border-b border-slate-700/60 pb-3">
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-300">Benchmark &amp; Many-Class Datasets</span>
              <div className="flex flex-wrap gap-1.5">
                {LIVE_DATASETS.filter((d) => d.group === 'benchmark').map((ds) => {
                  const active = dataset === ds.id
                  const isHovered = hoveredDataset?.ds?.id === ds.id
                  return (
                    <span
                      key={ds.id}
                      className="inline-flex"
                      onMouseEnter={(e) => showDatasetTooltip(ds, e.currentTarget)}
                      onMouseLeave={hideDatasetTooltip}
                    >
                      <button
                        type="button"
                        disabled={isRunning}
                        onClick={() => handleSelectDataset(ds)}
                        onFocus={(e) => showDatasetTooltip(ds, e.currentTarget)}
                        onBlur={hideDatasetTooltip}
                        aria-describedby={isHovered ? 'live-dataset-tooltip' : undefined}
                        className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-semibold transition disabled:opacity-50 ${
                          active
                            ? 'border-emerald-400/70 bg-emerald-500/20 text-emerald-200'
                            : 'border-slate-700/70 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                        }`}
                      >
                        {ds.label}
                      </button>
                    </span>
                  )
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-sky-300">Real-World Applications (New)</span>
              <div className="flex flex-wrap gap-1.5">
                {LIVE_DATASETS.filter((d) => d.group === 'application').map((ds) => {
                  const active = dataset === ds.id
                  const isHovered = hoveredDataset?.ds?.id === ds.id
                  return (
                    <span
                      key={ds.id}
                      className="inline-flex"
                      onMouseEnter={(e) => showDatasetTooltip(ds, e.currentTarget)}
                      onMouseLeave={hideDatasetTooltip}
                    >
                      <button
                        type="button"
                        disabled={isRunning}
                        onClick={() => handleSelectDataset(ds)}
                        onFocus={(e) => showDatasetTooltip(ds, e.currentTarget)}
                        onBlur={hideDatasetTooltip}
                        aria-describedby={isHovered ? 'live-dataset-tooltip' : undefined}
                        className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-semibold transition disabled:opacity-50 ${
                          active
                            ? 'border-sky-400/70 bg-sky-500/20 text-sky-200'
                            : 'border-slate-700/70 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                        }`}
                      >
                        {ds.label}
                      </button>
                    </span>
                  )
                })}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
            <span className="font-mono-num">{activeDsMeta.hparams}</span>
            <span
              className={`rounded-full px-2 py-0.5 font-medium ${
                !activeDsMeta.requiresCkpt
                  ? 'bg-emerald-500/15 text-emerald-300'
                  : 'bg-slate-800 text-slate-300'
              }`}
            >
              {!activeDsMeta.requiresCkpt
                ? 'No checkpoint needed'
                : healthStatus.data?.datasets?.[dataset]?.weights_available?.[String(seed)] === true
                ? `Seed ${seed} checkpoint ready`
                : `Requires ${activeDsMeta.ckptFolder}/cp_last_${seed}.pth.tar on backend`}
            </span>
          </div>
        </div>

        {/* Corruption pills OR Natural Field Shift info */}
        {isNaturalDataset ? (
          <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold text-emerald-200">
                Natural Domain Shift: PlantVillage (Lab) → PlantDoc (Field, 28 matched classes)
              </div>
              <span className="font-mono-num text-emerald-300">
                Total stream: {samplesPerCorruption.toLocaleString()} real field imgs
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-300">
              No synthetic corruptions applied — evaluates real-world lighting, cluttered leaf backgrounds, and camera angle shift from <code className="text-emerald-300">Project-AgML/plant_doc_classification</code>.
            </p>
          </div>
        ) : (
          <div>
            <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
              <span>
                {activeDsMeta.shortName} Corruptions ({selectedCorruptions.length}/15 selected)
              </span>
              <span className="font-mono-num text-slate-300">
                Total stream: {(selectedCorruptions.length * samplesPerCorruption).toLocaleString()} imgs
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {ALL_CORRUPTIONS.map((c) => {
                const active = selectedCorruptions.includes(c.id)
                return (
                  <button
                    key={c.id}
                    type="button"
                    disabled={isRunning}
                    onClick={() => toggleCorruption(c.id)}
                    className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-medium transition disabled:opacity-50 ${
                      active
                        ? 'border-emerald-400/50 bg-emerald-500/20 text-emerald-200'
                        : 'border-slate-700/70 bg-slate-900/60 text-slate-400 hover:border-slate-600 hover:text-slate-200'
                    }`}
                  >
                    {c.name}
                  </button>
                )
              })}
            </div>
          </div>
        )}

        {/* Parameters row + Start/Stop */}
        <div className="flex flex-col gap-3 border-t border-slate-700/60 pt-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-2 text-slate-300">
              <span>Samples / Corruption</span>
              <select
                value={samplesPerCorruption}
                disabled={isRunning}
                onChange={(e) => setSamplesPerCorruption(Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono-num text-slate-100 focus:border-emerald-400 focus:outline-none"
              >
                {SAMPLE_OPTIONS.map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>

            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5">
              <button
                type="button"
                disabled={isRunning}
                onClick={() => setResetPerCorruption(false)}
                className={`cursor-pointer rounded-md px-2.5 py-1 text-xs font-medium transition disabled:opacity-40 ${
                  !resetPerCorruption || isContinuousOnly ? 'bg-emerald-500 text-slate-950' : 'text-slate-300'
                }`}
              >
                Continuous Shift
              </button>
              <button
                type="button"
                disabled={isRunning || isContinuousOnly}
                title={isContinuousOnly ? 'Continuous Shift only for application datasets' : undefined}
                onClick={() => setResetPerCorruption(true)}
                className={`cursor-pointer rounded-md px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  resetPerCorruption && !isContinuousOnly ? 'bg-emerald-500 text-slate-950' : 'text-slate-300'
                }`}
              >
                Fully TTA
              </button>
            </div>

            <div className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-0.5">
              <span className="px-2 text-slate-400">Seed</span>
              {[0, 1, 2].map((s) => (
                <button
                  key={s}
                  type="button"
                  disabled={isRunning}
                  onClick={() => setSeed(s)}
                  className={`cursor-pointer rounded-md px-2 py-1 font-mono-num text-xs font-medium transition ${
                    seed === s ? 'bg-sky-500 text-slate-950' : 'text-slate-300'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              data-testid="live-log-toggle"
              onClick={() => setTerminalOpen((v) => !v)}
              className={`relative inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition sm:text-sm ${
                terminalOpen
                  ? 'border-emerald-400/60 bg-emerald-500/20 text-emerald-200'
                  : 'border-slate-700 bg-slate-900/80 text-slate-200 hover:bg-slate-800 hover:text-white'
              }`}
            >
              <Terminal className="h-4 w-4 text-emerald-400" />
              Log
              {!terminalOpen && unreadLogCount > 0 && (
                <span className="font-mono-num inline-flex min-w-[20px] items-center justify-center rounded-full bg-emerald-500 px-1.5 py-0.5 text-[10px] font-bold text-slate-950">
                  {unreadLogCount > 99 ? '99+' : unreadLogCount}
                </span>
              )}
            </button>
            {!isRunning ? (
              <button
                type="button"
                onClick={handleStartStream}
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 shadow-lg shadow-emerald-500/25 transition hover:bg-emerald-400 sm:text-sm"
              >
                <Play className="h-4 w-4" />
                Start Live Run
              </button>
            ) : (
              <button
                type="button"
                onClick={() => handleStopStream(false)}
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-rose-500 px-4 py-2 text-xs font-bold text-white shadow-lg shadow-rose-500/25 transition hover:bg-rose-400 sm:text-sm"
              >
                <Square className="h-4 w-4" />
                Stop Stream
              </button>
            )}
          </div>
        </div>

        {streamError && (
          <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{streamError}</span>
          </div>
        )}
      </section>

      {/* 4 Real-Time KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>BiTTA-Proposal (Live)</span>
            <TrendingUp className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 font-mono-num text-2xl font-bold text-emerald-400">
            {propMetric ? `${propMetric.cum_acc.toFixed(2)}%` : '—'}
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            {propMetric ? `Latest batch: ${propMetric.batch_acc.toFixed(2)}%` : 'Waiting for stream'}
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>BiTTA (Original) & Live Δ</span>
            <Radio className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2.5 font-mono-num">
            <span className="text-2xl font-bold text-sky-300">
              {baseMetric ? `${baseMetric.cum_acc.toFixed(2)}%` : '—'}
            </span>
            {liveDelta != null && (
              <span
                className={`text-sm font-bold ${
                  liveDelta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {liveDelta >= 0 ? '+' : ''}
                {liveDelta.toFixed(2)}%
              </span>
            )}
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            {baseMetric ? `Latest batch: ${baseMetric.batch_acc.toFixed(2)}%` : 'Waiting for stream'}
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Online Platt Calibration</span>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                propMetric?.platt_fitted
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'bg-amber-500/20 text-amber-300'
              }`}
            >
              {propMetric?.platt_fitted ? 'Active' : 'Warmup'}
            </span>
          </div>
          <div className="mt-2 font-mono-num text-lg font-bold text-slate-100">
            {propMetric?.platt_a != null
              ? `a=${propMetric.platt_a.toFixed(3)} · b=${propMetric.platt_b.toFixed(3)}`
              : 'a=— · b=—'}
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            {propMetric?.platt_n_pairs != null
              ? `${propMetric.platt_n_pairs} / 300 pairs${
                  propMetric.sel_mean_conf != null ? ` · μ(C)=${propMetric.sel_mean_conf.toFixed(3)}` : ''
                }`
              : 'Min 20 feedback pairs'}
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Throughput & Progress</span>
            <Gauge className="h-4 w-4 text-purple-400" />
          </div>
          <div className="mt-2 font-mono-num text-xl font-bold text-slate-100">
            {processedImages.toLocaleString()} / {totalImagesTarget.toLocaleString()} imgs
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-emerald-400 transition-all duration-200"
              style={{ width: `${progressPct}%` }}
            />
          </div>
          <p className="mt-1.5 font-mono-num text-[11px] text-slate-400">
            {latestBatch
              ? `${latestBatch.batch_time_ms.toFixed(0)} ms/batch · ${latestBatch.elapsed_s.toFixed(1)}s · ${deviceLabel}`
              : `Device: ${deviceLabel}`}
          </p>
        </div>
      </section>

      {/* Live Accuracy Trajectory Chart */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100 sm:text-base">
              Real-Time Online Cumulative Accuracy (%)
            </h3>
            <p className="text-xs text-slate-400">
              Batch-by-batch adaptation curve updated live as SSE events arrive ({meta?.setting || (resetPerCorruption ? 'Fully TTA' : 'Continuous Shift')})
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {isRunning && history.length > 0 && livePhase?.phase === 'data' && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/35 bg-amber-500/10 px-3 py-1 font-mono-num text-[11px] font-medium text-amber-200">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                {livePhase.message}
              </span>
            )}
            {doneSummary && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono-num text-xs font-semibold text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Completed in {doneSummary.elapsed_s}s
              </span>
            )}
          </div>
        </div>

        <div className="h-[300px] w-full">
          {history.length === 0 ? (
            isRunning ? (
              <div
                data-testid="live-phase-banner"
                className="flex h-full flex-col items-center justify-center gap-3 rounded-xl border border-emerald-500/30 bg-slate-950/60 px-6 text-center"
              >
                <Loader2 className="h-7 w-7 animate-spin text-emerald-400" />
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-slate-100">
                    Preparing Live Pipeline
                    <span className="ml-2 font-mono-num text-xs font-medium text-emerald-300">
                      {phaseElapsedSec}s elapsed
                    </span>
                  </p>
                  <p className="max-w-xl font-mono-num text-xs text-slate-300">
                    {livePhase?.message || 'Loading model checkpoints and first domain...'}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setTerminalOpen(true)}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-slate-800"
                >
                  <Terminal className="h-3.5 w-3.5" />
                  Open Log Terminal
                </button>
              </div>
            ) : (
              <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-700/80 text-xs text-slate-400">
                Connect a backend and click <strong className="mx-1 text-emerald-300">Start Live Run</strong> to stream real-time adaptation curves.
              </div>
            )
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="rgba(148, 163, 184, 0.14)" strokeDasharray="3 3" />
                <XAxis
                  dataKey="batch"
                  stroke="#94A3B8"
                  tick={{ fontSize: 11 }}
                  tickLine={false}
                />
                <YAxis
                  domain={['auto', 'auto']}
                  stroke="#94A3B8"
                  tick={{ fontSize: 11 }}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip content={<LiveTooltip />} />
                {domainBoundaries.map((b) => (
                  <ReferenceLine
                    key={b.batch}
                    x={b.batch}
                    stroke="rgba(148, 163, 184, 0.35)"
                    strokeDasharray="4 4"
                    label={{
                      value: b.label,
                      position: 'top',
                      fill: '#94A3B8',
                      fontSize: 10,
                    }}
                  />
                ))}
                <Line
                  type="monotone"
                  dataKey="proposalCum"
                  name="BiTTA-Proposal"
                  stroke="#10B981"
                  strokeWidth={2.5}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="baselineCum"
                  name="BiTTA (Original)"
                  stroke="#38BDF8"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      </section>

      {/* Live Queried Samples (k = 3 per batch) */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100 sm:text-base">
              Live Oracle Queries (k = 3 Samples Selected in Latest Batch)
            </h3>
            <p className="text-xs text-slate-400">
              Compares which 3 images BiTTA-Proposal (max h_b(p̂)) vs BiTTA Original (min C(x)) asked the 1-bit oracle.
            </p>
          </div>
          {latestBatch && (
            <span className="font-mono-num text-xs text-slate-300">
              Batch {latestBatch.batch_idx + 1}/{latestBatch.total_batches} · {latestBatch.corruption}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {[
            {
              id: 'bitta_proposal',
              title: 'BiTTA-Proposal (h_b(p̂) + Platt)',
              accent: 'border-emerald-500/35 text-emerald-300',
              items: latestBatch?.queried_samples?.bitta_proposal || [],
            },
            {
              id: 'bitta_baseline',
              title: 'BiTTA Original (min C(x))',
              accent: 'border-sky-500/35 text-sky-300',
              items: latestBatch?.queried_samples?.bitta_baseline || [],
            },
          ].map((panel) => (
            <div
              key={panel.id}
              className="rounded-xl border border-slate-700/70 bg-slate-900/55 p-3.5"
            >
              <div className={`mb-3 inline-flex items-center gap-2 rounded-lg border px-2.5 py-1 text-xs font-semibold ${panel.accent}`}>
                {panel.title}
              </div>

              {panel.items.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">
                  No queried samples streamed yet.
                </p>
              ) : (
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                  {panel.items.map((sample, idx) => (
                    <div
                      key={`${panel.id}-${idx}`}
                      className="flex flex-col gap-2 rounded-xl border border-slate-700/70 bg-slate-950/60 p-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <img
                          src={sample.img_b64}
                          alt={`${sample.gt_name} live query`}
                          className="pixel-img h-14 w-14 rounded-lg border border-slate-700/80 object-cover"
                        />
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-mono-num text-[10px] font-semibold ${
                            sample.is_correct
                              ? 'bg-emerald-500/20 text-emerald-300'
                              : 'bg-rose-500/20 text-rose-300'
                          }`}
                        >
                          {sample.is_correct ? (
                            <>
                              <CheckCircle2 className="h-3 w-3" />
                              Correct (1)
                            </>
                          ) : (
                            <>
                              <XCircle className="h-3 w-3" />
                              Wrong (0)
                            </>
                          )}
                        </span>
                      </div>
                      <div className="space-y-0.5 text-[11px]">
                        <div className="truncate text-slate-400">
                          GT: <span className="font-medium text-slate-200">{sample.gt_name}</span>
                        </div>
                        <div className="truncate text-slate-400">
                          Pred:{' '}
                          <span
                            className={`font-medium ${
                              sample.is_correct ? 'text-emerald-300' : 'text-rose-300'
                            }`}
                          >
                            {sample.pred_name}
                          </span>
                        </div>
                        {sample.conf != null && (
                          <div className="mt-1.5 space-y-0.5 border-t border-slate-800 pt-1.5 font-mono-num text-[10px] text-slate-300">
                            <div>C(x) = {Number(sample.conf).toFixed(3)}</div>
                            {sample.p_hat != null ? (
                              <div className="text-emerald-300">
                                p̂ = {Number(sample.p_hat).toFixed(3)} · h<sub>b</sub> ={' '}
                                {Number(sample.h_b).toFixed(3)}
                              </div>
                            ) : sample.selection_rule === 'mc_conf_warmup' ? (
                              <div className="text-amber-300/90">Warmup (MC-Conf)</div>
                            ) : null}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      <LiveResultsSummary
        runHistory={runHistory}
        activeRunPreview={activeRunPreview}
        selectedRunId={selectedRunId}
        onSelectRun={setSelectedRunId}
        onClearHistory={() => {
          setRunHistory([])
          setSelectedRunId(null)
        }}
      />

      <LiveTerminalDrawer
        open={terminalOpen}
        onClose={() => setTerminalOpen(false)}
        logs={logs}
        onClear={() => {
          setLogs([])
          setUnreadLogCount(0)
        }}
        isRunning={isRunning}
        currentPhase={livePhase}
      />

      {hoveredDataset && (
        <div
          id="live-dataset-tooltip"
          role="tooltip"
          data-testid="dataset-hover-tooltip"
          style={{
            left: `${hoveredDataset.clampedX}px`,
            top: `${hoveredDataset.topY - 10}px`,
          }}
          className={`pointer-events-none fixed z-50 w-[330px] max-w-[calc(100vw-24px)] -translate-x-1/2 -translate-y-full rounded-xl border bg-slate-900/95 p-3.5 text-left shadow-2xl backdrop-blur-md ${
            hoveredDataset.ds.group === 'benchmark'
              ? 'border-emerald-500/45'
              : 'border-sky-500/45'
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <span className="text-xs font-semibold text-slate-100 sm:text-[13px]">
              {hoveredDataset.ds.tooltip.title}
            </span>
            <span
              className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                hoveredDataset.ds.group === 'benchmark'
                  ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                  : 'border-sky-500/35 bg-sky-500/15 text-sky-300'
              }`}
            >
              {hoveredDataset.ds.tooltip.domainBadge}
            </span>
          </div>

          <p className="mt-1.5 text-[11px] leading-relaxed text-slate-300">
            {hoveredDataset.ds.tooltip.description}
          </p>

          <div className="mt-2.5 flex flex-wrap gap-1.5">
            {hoveredDataset.ds.tooltip.chips.map((chip) => (
              <span
                key={chip}
                className="rounded-md border border-slate-700/80 bg-slate-800/80 px-2 py-0.5 font-mono-num text-[10px] text-slate-200"
              >
                {chip}
              </span>
            ))}
          </div>

          <span
            aria-hidden="true"
            style={{ left: `calc(50% + ${hoveredDataset.arrowOffset}px)` }}
            className={`absolute -bottom-1.5 h-3 w-3 -translate-x-1/2 rotate-45 border-r border-b bg-slate-900/95 ${
              hoveredDataset.ds.group === 'benchmark'
                ? 'border-emerald-500/45'
                : 'border-sky-500/45'
            }`}
          />
        </div>
      )}
    </div>
  )
}
