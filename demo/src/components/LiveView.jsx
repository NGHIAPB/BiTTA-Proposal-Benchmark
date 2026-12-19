import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Gauge,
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

const STORAGE_KEY = 'bitta_live_backend_url'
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
  },
]

function normalizeBaseUrl(raw) {
  return String(raw || '').trim().replace(/\/+$/, '')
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

export default function LiveView() {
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

  const eventSourceRef = useRef(null)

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
      return
    }
    setHealthStatus({ state: 'checking', data: null, error: null })
    try {
      const res = await fetch(`${cleanUrl}/api/health`)
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`)
      }
      const json = await res.json()
      setHealthStatus({ state: 'connected', data: json, error: null })
    } catch (err) {
      setHealthStatus({ state: 'error', data: null, error: err.message || 'Connection failed' })
    }
  }

  async function handleCheckHealth() {
    await checkHealthForUrl(normalizedUrl)
  }

  async function handleAutoDetect(gistIdOverride) {
    const gid = String(gistIdOverride ?? BACKEND_GIST_ID).trim()
    if (!gid) {
      setHealthStatus({
        state: 'error',
        data: null,
        error: 'Auto-detect requires VITE_BACKEND_GIST_ID (or use a Magic Link ?tab=live&backend=...).',
      })
      return
    }
    setDetectStatus('detecting')
    setHealthStatus({ state: 'checking', data: null, error: null })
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
      await checkHealthForUrl(detectedUrl)
    } catch (err) {
      setHealthStatus({
        state: 'error',
        data: null,
        error: err.message || 'Auto-detect failed',
      })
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
    if (resolvedGistId) {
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

  function handleStopStream() {
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
      eventSourceRef.current = null
    }
    setStreamState((prev) => (prev === 'streaming' || prev === 'connecting' ? 'idle' : prev))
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
      setStreamError('Please enter and verify a Backend URL before starting a live run.')
      setStreamState('error')
      return
    }
    handleStopStream()

    setStreamError(null)
    setMeta(null)
    setHistory([])
    setLatestBatch(null)
    setDoneSummary(null)
    setStreamState('connecting')

    const activeDsMeta = LIVE_DATASETS.find((d) => d.id === dataset) || LIVE_DATASETS[0]
    const isNatural = activeDsMeta.shiftMode === 'natural'
    const domains = isNatural ? ['field_natural'] : selectedCorruptions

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

    es.addEventListener('meta', (ev) => {
      const payload = JSON.parse(ev.data)
      setMeta(payload)
      setStreamState('streaming')
    })

    es.addEventListener('batch', (ev) => {
      const payload = JSON.parse(ev.data)
      const prop = payload.metrics?.bitta_proposal
      const base = payload.metrics?.bitta_baseline
      const cMeta = ALL_CORRUPTIONS.find((c) => c.id === payload.corruption)
      const domainName =
        cMeta?.name || (payload.corruption === 'field_natural' ? 'Field (Natural)' : payload.corruption)
      const domainShort =
        cMeta?.short || (payload.corruption === 'field_natural' ? 'Field' : payload.corruption)

      setLatestBatch(payload)
      setStreamState('streaming')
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
    })

    es.addEventListener('done', (ev) => {
      const payload = JSON.parse(ev.data)
      setDoneSummary(payload)
      setStreamState('done')
      es.close()
      eventSourceRef.current = null
    })

    es.addEventListener('error', (ev) => {
      if (ev.data) {
        try {
          const payload = JSON.parse(ev.data)
          setStreamError(payload.message || 'Backend stream reported an error.')
        } catch {
          setStreamError('Backend stream reported an error.')
        }
        setStreamState('error')
        es.close()
        eventSourceRef.current = null
      } else if (es.readyState === EventSource.CLOSED) {
        setStreamState((prev) => (prev === 'done' ? 'done' : 'idle'))
      } else {
        setStreamError('SSE connection interrupted. Check that the Colab tunnel is still running.')
        setStreamState('error')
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

  return (
    <div className="space-y-5">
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
                  return (
                    <button
                      key={ds.id}
                      type="button"
                      disabled={isRunning}
                      onClick={() => handleSelectDataset(ds)}
                      className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-semibold transition disabled:opacity-50 ${
                        active
                          ? 'border-emerald-400/70 bg-emerald-500/20 text-emerald-200'
                          : 'border-slate-700/70 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      {ds.label}
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-sky-300">Real-World Applications (New)</span>
              <div className="flex flex-wrap gap-1.5">
                {LIVE_DATASETS.filter((d) => d.group === 'application').map((ds) => {
                  const active = dataset === ds.id
                  return (
                    <button
                      key={ds.id}
                      type="button"
                      disabled={isRunning}
                      onClick={() => handleSelectDataset(ds)}
                      className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-semibold transition disabled:opacity-50 ${
                        active
                          ? 'border-sky-400/70 bg-sky-500/20 text-sky-200'
                          : 'border-slate-700/70 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      {ds.label}
                    </button>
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
                onClick={handleStopStream}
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
          {doneSummary && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono-num text-xs font-semibold text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Completed in {doneSummary.elapsed_s}s
            </span>
          )}
        </div>

        <div className="h-[300px] w-full">
          {history.length === 0 ? (
            <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-700/80 text-xs text-slate-400">
              Connect a backend and click <strong className="mx-1 text-emerald-300">Start Live Run</strong> to stream real-time adaptation curves.
            </div>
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
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
