import React, { useEffect, useMemo, useState } from 'react'
import {
  Play,
  Pause,
  RotateCcw,
  TrendingUp,
  Award,
  AlertTriangle,
  Gauge,
  CheckCircle2,
  XCircle,
  Eye,
  X,
  SlidersHorizontal,
  Database,
} from 'lucide-react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
} from 'recharts'

const CATEGORY_STYLE = {
  Noise: 'border-rose-500/35 text-rose-300 bg-rose-500/10',
  Blur: 'border-sky-500/35 text-sky-300 bg-sky-500/10',
  Weather: 'border-teal-500/35 text-teal-300 bg-teal-500/10',
  Digital: 'border-amber-500/35 text-amber-300 bg-amber-500/10',
}

const DATASET_TABS = [
  { id: 'cifar100', label: 'CIFAR-100-C (100 classes)' },
  { id: 'tiny_imagenet', label: 'Tiny-ImageNet-C (200 classes)' },
]

function CustomTooltip({ active, payload, methods, metricMode }) {
  if (!active || !payload || !payload.length) return null
  const row = payload[0].payload
  const propVal = row[metricMode === 'cumAcc' ? 'cum_bitta_proposal' : 'cur_bitta_proposal']
  const baseVal = row[metricMode === 'cumAcc' ? 'cum_bitta_baseline' : 'cur_bitta_baseline']
  const delta = propVal != null && baseVal != null ? propVal - baseVal : 0

  return (
    <div className="glass-card min-w-[230px] rounded-xl p-3 text-xs shadow-2xl">
      <div className="mb-2 flex items-center justify-between gap-3 border-b border-slate-700/70 pb-1.5">
        <span className="font-semibold text-slate-100">{row.corruptionName}</span>
        <span className="font-mono-num text-[11px] text-slate-400">
          Batch {row.batchIdx + 1}/156
        </span>
      </div>
      <div className="space-y-1">
        {methods.map((m) => {
          const key = `${metricMode === 'cumAcc' ? 'cum_' : 'cur_'}${m.id}`
          const val = row[key]
          if (val == null) return null
          return (
            <div key={m.id} className="flex items-center justify-between gap-4">
              <span className="flex items-center gap-1.5 text-slate-200">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: m.color }}
                />
                <span className={m.id === 'bitta_proposal' ? 'font-semibold text-emerald-300' : ''}>
                  {m.name}
                </span>
              </span>
              <span className="font-mono-num font-semibold text-slate-100">
                {val.toFixed(2)}%
              </span>
            </div>
          )
        })}
      </div>
      <div className="mt-2 flex items-center justify-between border-t border-slate-700/70 pt-1.5">
        <span className="text-slate-400">Δ vs Original BiTTA</span>
        <span
          className={`font-mono-num font-bold ${
            delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
          }`}
        >
          {delta >= 0 ? '+' : ''}
          {delta.toFixed(2)}%
        </span>
      </div>
    </div>
  )
}

export default function ContinuousView({ datasets }) {
  const [datasetId, setDatasetId] = useState('cifar100')
  const activeBundle = datasets[datasetId] || datasets.cifar100
  const { data, samples } = activeBundle

  const [seedKey, setSeedKey] = useState('avg')
  const [frameIdx, setFrameIdx] = useState(239)
  const [isPlaying, setIsPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)
  const [metricMode, setMetricMode] = useState('cumAcc')
  const [sampleFilter, setSampleFilter] = useState('wins')
  const [selectedSample, setSelectedSample] = useState(null)
  const [visibleMethods, setVisibleMethods] = useState(() =>
    Object.fromEntries(data.methods.map((m) => [m.id, true]))
  )

  const timeline = data.timelines[seedKey]
  const totalFrames = timeline.length
  const currentFrame = timeline[Math.min(frameIdx, totalFrames - 1)]

  const propMethod = data.methods.find((m) => m.id === 'bitta_proposal')
  const baseMethod = data.methods.find((m) => m.id === 'bitta_baseline')
  const endDelta = propMethod.mean - baseMethod.mean

  const handleSelectDataset = (nextId) => {
    if (nextId === datasetId || !datasets[nextId]) return
    const nextTotal = datasets[nextId].data.timelines[seedKey].length
    setIsPlaying(false)
    setSelectedSample(null)
    setDatasetId(nextId)
    setFrameIdx(nextTotal - 1)
  }

  useEffect(() => {
    if (!isPlaying) return undefined
    const delayMs = Math.max(45, Math.round(280 / speed))
    const timer = setInterval(() => {
      setFrameIdx((prev) => {
        if (prev >= totalFrames - 1) {
          setIsPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, delayMs)
    return () => clearInterval(timer)
  }, [isPlaying, speed, totalFrames])

  const chartData = useMemo(() => {
    return timeline.slice(0, frameIdx + 1).map((f) => {
      const entry = {
        frame: f.frame,
        corruptionId: f.corruptionId,
        corruptionName: f.corruptionName,
        corruptionShort: f.corruptionShort,
        batchIdx: f.batchIdx,
        label: f.batchIdx === 0 ? f.corruptionShort : '',
      }
      data.methods.forEach((m) => {
        entry[`cum_${m.id}`] = f.cumAcc[m.id]
        entry[`cur_${m.id}`] = f.acc[m.id]
      })
      return entry
    })
  }, [timeline, frameIdx, data.methods])

  const corruptionTicks = useMemo(
    () =>
      data.corruptions.map((c, idx) => ({
        frame: idx * 16,
        shortName: c.shortName,
      })),
    [data.corruptions]
  )

  const activeMetricMap = currentFrame[metricMode]
  const propAcc = activeMetricMap.bitta_proposal
  const baseAcc = activeMetricMap.bitta_baseline
  const sarAcc = activeMetricMap.sar
  const deltaVsBase = propAcc - baseAcc
  const deltaVsSar = propAcc - sarAcc

  const currentCorruptionId = currentFrame.corruptionId
  const rawCorruptionSamples = samples?.byCorruption?.[currentCorruptionId] || []

  const filteredSamples = useMemo(() => {
    if (sampleFilter === 'wins') {
      return rawCorruptionSamples.filter(
        (s) => s.preds.bitta_proposal === s.gt && s.preds.bitta_baseline !== s.gt
      )
    }
    if (sampleFilter === 'collapse') {
      return rawCorruptionSamples.filter(
        (s) =>
          s.preds.bitta_proposal === s.gt &&
          (s.preds.eata !== s.gt || s.preds.tent !== s.gt)
      )
    }
    return rawCorruptionSamples
  }, [rawCorruptionSamples, sampleFilter])

  const handleTogglePlay = () => {
    if (!isPlaying && frameIdx >= totalFrames - 1) {
      setFrameIdx(0)
    }
    setIsPlaying((v) => !v)
  }

  const handleReset = () => {
    setIsPlaying(false)
    setFrameIdx(0)
  }

  const handleJumpCorruption = (cIdx) => {
    setIsPlaying(false)
    setFrameIdx(cIdx * 16 + 15)
  }

  const toggleMethod = (id) => {
    setVisibleMethods((prev) => ({ ...prev, [id]: !prev[id] }))
  }

  return (
    <div className="space-y-5">
      {/* Dataset Switcher + Stream Control Bar */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2 border-b border-slate-700/60 pb-3">
          <div className="flex items-center gap-2 text-xs text-slate-300">
            <Database className="h-4 w-4 text-emerald-400" />
            <span className="font-semibold text-slate-100">Replay Dataset:</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {DATASET_TABS.map((ds) => (
              <button
                key={ds.id}
                type="button"
                onClick={() => handleSelectDataset(ds.id)}
                className={`cursor-pointer rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                  datasetId === ds.id
                    ? 'border-emerald-400/70 bg-emerald-500/20 text-emerald-200 shadow-sm'
                    : 'border-slate-700/80 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                }`}
              >
                {ds.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={handleTogglePlay}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 shadow-sm shadow-emerald-500/25 transition hover:bg-emerald-400 focus:outline-none focus-visible:ring-2 focus-visible:ring-white"
            >
              {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              {isPlaying ? 'Pause Stream' : frameIdx >= totalFrames - 1 ? 'Replay Stream' : 'Play Stream'}
            </button>

            <button
              type="button"
              onClick={handleReset}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-600/80 bg-slate-800/70 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-white"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>

            <div className="flex items-center gap-1 rounded-xl border border-slate-700/80 bg-slate-900/70 p-1">
              {[1, 2, 4, 8].map((sp) => (
                <button
                  key={sp}
                  type="button"
                  onClick={() => setSpeed(sp)}
                  className={`cursor-pointer rounded-lg px-2.5 py-1 font-mono-num text-xs font-medium transition ${
                    speed === sp
                      ? 'bg-slate-700 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {sp}x
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-slate-400">Run View:</span>
            {[
              { id: 'avg', label: '3-Seed Mean' },
              { id: 'seed0', label: 'Seed 0' },
              { id: 'seed1', label: 'Seed 1' },
              { id: 'seed2', label: 'Seed 2' },
            ].map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => setSeedKey(s.id)}
                className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                  seedKey === s.id
                    ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-300'
                    : 'border-slate-700/80 bg-slate-800/50 text-slate-300 hover:bg-slate-700/60'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        {/* Scrubber */}
        <div className="mt-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span>
              Timeline Cursor:{' '}
              <strong className="font-mono-num text-slate-100">
                #{currentFrame.corruptionIdx + 1}/15 {currentFrame.corruptionName}
              </strong>{' '}
              · Batch{' '}
              <span className="font-mono-num text-slate-200">
                {currentFrame.batchIdx + 1}/156
              </span>
            </span>
            <span className="font-mono-num">
              {currentFrame.samplesProcessed.toLocaleString()} / 149,760 images processed
            </span>
          </div>
          <input
            type="range"
            aria-label="Continuous stream timeline scrubber"
            min={0}
            max={totalFrames - 1}
            value={frameIdx}
            onChange={(e) => {
              setIsPlaying(false)
              setFrameIdx(Number(e.target.value))
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-700 accent-emerald-500"
          />
        </div>

        {/* 15 Corruption Quick Jump Pills */}
        <div className="mt-3 flex flex-wrap gap-1.5">
          {data.corruptions.map((c, idx) => {
            const isActive = idx === currentFrame.corruptionIdx
            const isPassed = idx < currentFrame.corruptionIdx
            return (
              <button
                key={c.id}
                type="button"
                onClick={() => handleJumpCorruption(idx)}
                className={`cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                  isActive
                    ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200 shadow-sm'
                    : isPassed
                    ? 'border-slate-600/80 bg-slate-800/80 text-slate-200 hover:border-slate-500'
                    : 'border-slate-800 bg-slate-900/50 text-slate-500 hover:text-slate-300'
                }`}
              >
                <span className="font-mono-num mr-1 opacity-70">{idx + 1}.</span>
                {c.shortName}
              </button>
            )
          })}
        </div>
      </section>

      {/* 4 KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="glass-card rounded-2xl border-l-4 border-l-emerald-500 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>BiTTA-Proposal Accuracy</span>
            <Award className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono-num text-3xl font-bold text-emerald-400">
              {propAcc.toFixed(2)}%
            </span>
            <span className="text-xs text-slate-400">
              ({metricMode === 'cumAcc' ? 'Stream Mean' : 'Current Domain'})
            </span>
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            Final 15-domain avg:{' '}
            <span className="text-slate-200">
              {propMethod.mean.toFixed(2)} ± {propMethod.std.toFixed(2)}%
            </span>
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Gain vs Original BiTTA</span>
            <TrendingUp
              className={`h-4 w-4 ${deltaVsBase >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}
            />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span
              className={`font-mono-num text-3xl font-bold ${
                deltaVsBase >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {deltaVsBase >= 0 ? '+' : ''}
              {deltaVsBase.toFixed(2)}%
            </span>
            <span className="font-mono-num text-xs text-slate-400">
              ({baseAcc.toFixed(2)}% base)
            </span>
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            End-of-stream Δ:{' '}
            <span className="text-emerald-300">
              {endDelta >= 0 ? '+' : ''}
              {endDelta.toFixed(2)}%
            </span>{' '}
            ({propMethod.mean.toFixed(2)} vs {baseMethod.mean.toFixed(2)})
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Gain vs SAR* / Collapse Alert</span>
            <AlertTriangle className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span
              className={`font-mono-num text-3xl font-bold ${
                deltaVsSar >= 0 ? 'text-sky-400' : 'text-rose-400'
              }`}
            >
              {deltaVsSar >= 0 ? '+' : ''}
              {deltaVsSar.toFixed(2)}%
            </span>
            <span className="font-mono-num text-xs text-slate-400">
              ({sarAcc.toFixed(2)}% SAR*)
            </span>
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            TENT*: <span className="text-pink-300">{activeMetricMap.tent.toFixed(2)}%</span> · EATA*:{' '}
            <span className="text-rose-400">{activeMetricMap.eata.toFixed(2)}%</span>
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Active Corruption Shift</span>
            <Gauge className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <span className="truncate text-xl font-bold text-slate-100">
              {currentFrame.corruptionName}
            </span>
            <span
              className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                CATEGORY_STYLE[currentFrame.category]
              }`}
            >
              {currentFrame.category}
            </span>
          </div>
          <p className="mt-1.5 font-mono-num text-xs text-slate-400">
            Domain {currentFrame.corruptionIdx + 1}/15 · Frame {frameIdx + 1}/{totalFrames}
          </p>
        </div>
      </section>

      {/* Main Chart */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Online Adaptation Trajectory Across 15 Sequential Corruptions ({data.dataset})
            </h2>
            <p className="text-xs text-slate-400">
              No model reset between corruptions · Binary feedback budget k=3 / 64-image batch
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-xl border border-slate-700/80 bg-slate-900/70 p-1">
              <button
                type="button"
                onClick={() => setMetricMode('cumAcc')}
                className={`cursor-pointer rounded-lg px-3 py-1 text-xs font-medium transition ${
                  metricMode === 'cumAcc'
                    ? 'bg-slate-700 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Cumulative Mean (%)
              </button>
              <button
                type="button"
                onClick={() => setMetricMode('acc')}
                className={`cursor-pointer rounded-lg px-3 py-1 text-xs font-medium transition ${
                  metricMode === 'acc'
                    ? 'bg-slate-700 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Per-Corruption Online (%)
              </button>
            </div>
          </div>
        </div>

        {/* Method visibility toggles */}
        <div className="mb-3 flex flex-wrap gap-2">
          {data.methods.map((m) => {
            const active = visibleMethods[m.id]
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => toggleMethod(m.id)}
                className={`inline-flex cursor-pointer items-center gap-2 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                  active
                    ? 'border-slate-600 bg-slate-800/80 text-slate-100'
                    : 'border-slate-800 bg-slate-900/40 text-slate-500 opacity-60'
                }`}
              >
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: m.color }}
                />
                <span>{m.name}</span>
                <span className="font-mono-num text-[11px] text-slate-400">
                  {activeMetricMap[m.id].toFixed(1)}%
                </span>
              </button>
            )
          })}
        </div>

        <div className="h-[340px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 16, left: -10, bottom: 8 }}>
              <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
              <XAxis
                dataKey="frame"
                type="number"
                domain={[0, totalFrames - 1]}
                ticks={corruptionTicks.map((t) => t.frame)}
                tickFormatter={(val) => {
                  const found = corruptionTicks.find((t) => t.frame === val)
                  return found ? found.shortName : ''
                }}
                stroke="#64748B"
                tick={{ fill: '#94A3B8', fontSize: 11 }}
              />
              <YAxis
                domain={datasetId === 'tiny_imagenet' ? [0, 60] : [0, 90]}
                stroke="#64748B"
                tick={{ fill: '#94A3B8', fontSize: 11 }}
                tickFormatter={(v) => `${v}%`}
              />
              <Tooltip
                content={<CustomTooltip methods={data.methods} metricMode={metricMode} />}
              />
              {corruptionTicks.map((t) => (
                <ReferenceLine
                  key={t.frame}
                  x={t.frame}
                  stroke="rgba(148,163,184,0.18)"
                  strokeDasharray="2 4"
                />
              ))}
              {data.methods.map(
                (m) =>
                  visibleMethods[m.id] && (
                    <Line
                      key={m.id}
                      type="monotone"
                      dataKey={`${metricMode === 'cumAcc' ? 'cum_' : 'cur_'}${m.id}`}
                      name={m.name}
                      stroke={m.color}
                      strokeWidth={m.id === 'bitta_proposal' ? 3 : 1.9}
                      dot={false}
                      isAnimationActive={false}
                    />
                  )
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Authentic Corrupted Image Stream Grid */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="mb-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Authentic {data.dataset} Predictions —{' '}
              <span className="text-emerald-400">{currentFrame.corruptionName}</span> (Seed 0)
            </h2>
            <p className="text-xs text-slate-400">
              Real {datasetId === 'tiny_imagenet' ? '64x64 (224x224 eval)' : '32x32'} corrupted test images aligned to logged online predictions before batch adaptation
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <SlidersHorizontal className="mr-1 h-3.5 w-3.5 text-slate-400" />
            {[
              { id: 'wins', label: 'Proposal Wins vs Original BiTTA' },
              { id: 'collapse', label: 'TENT*/EATA* Collapse Cases' },
              { id: 'all', label: 'All Stream Samples' },
            ].map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setSampleFilter(f.id)}
                className={`cursor-pointer rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                  sampleFilter === f.id
                    ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-300'
                    : 'border-slate-700/80 bg-slate-800/50 text-slate-300 hover:bg-slate-700/60'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {filteredSamples.slice(0, 12).map((item) => {
            const gtName = samples.classes[item.gt]
            const propName = samples.classes[item.preds.bitta_proposal]
            const baseName = samples.classes[item.preds.bitta_baseline]
            const propOk = item.preds.bitta_proposal === item.gt
            const baseOk = item.preds.bitta_baseline === item.gt

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setSelectedSample(item)}
                className="group cursor-pointer rounded-xl border border-slate-700/70 bg-slate-900/65 p-3 text-left transition hover:border-emerald-400/50 hover:bg-slate-800/80 focus:outline-none focus-visible:ring-2 focus-visible:ring-white"
              >
                <div className="flex items-start gap-3">
                  <img
                    src={item.img}
                    alt={`${data.dataset} ${gtName}`}
                    className="pixel-img h-16 w-16 shrink-0 rounded-lg border border-slate-600/80 object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-semibold text-slate-100">
                        GT: {gtName}
                      </span>
                      <span className="font-mono-num text-[10px] text-slate-400">
                        B{item.batchIdx + 1}
                      </span>
                    </div>

                    <div className="mt-1.5 space-y-1 text-[11px]">
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-slate-400">Proposal:</span>
                        <span
                          className={`inline-flex items-center gap-1 truncate font-medium ${
                            propOk ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {propOk ? (
                            <CheckCircle2 className="h-3 w-3 shrink-0" />
                          ) : (
                            <XCircle className="h-3 w-3 shrink-0" />
                          )}
                          <span className="truncate">{propName}</span>
                        </span>
                      </div>

                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-slate-400">Orig BiTTA:</span>
                        <span
                          className={`inline-flex items-center gap-1 truncate font-medium ${
                            baseOk ? 'text-sky-300' : 'text-rose-400'
                          }`}
                        >
                          {baseOk ? (
                            <CheckCircle2 className="h-3 w-3 shrink-0" />
                          ) : (
                            <XCircle className="h-3 w-3 shrink-0" />
                          )}
                          <span className="truncate">{baseName}</span>
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="mt-2.5 flex items-center justify-between border-t border-slate-800 pt-2 text-[10px] text-slate-400">
                  <div className="flex items-center gap-2">
                    {['sar', 'simatta', 'tent', 'eata'].map((mid) => {
                      const ok = item.preds[mid] === item.gt
                      return (
                        <span key={mid} className="inline-flex items-center gap-1 uppercase">
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              ok ? 'bg-emerald-400' : 'bg-rose-500/80'
                            }`}
                          />
                          {mid === 'simatta' ? 'SIM' : mid.toUpperCase()}
                        </span>
                      )
                    })}
                  </div>
                  <Eye className="h-3.5 w-3.5 text-slate-500 transition group-hover:text-emerald-300" />
                </div>
              </button>
            )
          })}
        </div>
      </section>

      {/* Per-Corruption 15x6 Table */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <h2 className="mb-3 text-base font-semibold text-slate-100">
          Per-Corruption Final Accuracy Breakdown — {data.dataset} (3-Seed Mean %)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-xs">
            <thead>
              <tr className="border-b border-slate-700/80 text-slate-400">
                <th className="py-2.5 pr-3 font-medium">Corruption</th>
                {data.methods.map((m) => (
                  <th key={m.id} className="px-2 py-2.5 text-right font-medium">
                    <span className={m.id === 'bitta_proposal' ? 'text-emerald-400' : ''}>
                      {m.name}
                    </span>
                  </th>
                ))}
                <th className="pl-3 py-2.5 text-right font-medium text-emerald-300">
                  Δ vs BiTTA
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {data.corruptions.map((c, idx) => {
                const row = data.perCorruption[c.id]
                const vals = data.methods.map((m) => row[m.id].mean)
                const maxVal = Math.max(...vals)
                const delta = row.bitta_proposal.mean - row.bitta_baseline.mean
                return (
                  <tr
                    key={c.id}
                    onClick={() => handleJumpCorruption(idx)}
                    className={`cursor-pointer transition hover:bg-slate-800/60 ${
                      c.id === currentCorruptionId ? 'bg-emerald-500/10' : ''
                    }`}
                  >
                    <td className="py-2 pr-3 font-medium text-slate-200">
                      <span className="font-mono-num mr-1.5 text-slate-500">{idx + 1}.</span>
                      {c.name}
                    </td>
                    {data.methods.map((m) => {
                      const v = row[m.id].mean
                      const isBest = Math.abs(v - maxVal) < 1e-6
                      return (
                        <td
                          key={m.id}
                          className={`px-2 py-2 text-right font-mono-num ${
                            isBest ? 'font-bold text-emerald-400' : 'text-slate-300'
                          }`}
                        >
                          {v.toFixed(2)}
                        </td>
                      )
                    })}
                    <td
                      className={`pl-3 py-2 text-right font-mono-num font-semibold ${
                        delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {delta >= 0 ? '+' : ''}
                      {delta.toFixed(2)}
                    </td>
                  </tr>
                )
              })}
            </tbody>
            <tfoot>
              <tr className="border-t-2 border-slate-600/80 bg-slate-900/50 font-semibold">
                <td className="py-2.5 pr-3 text-slate-100">Mean ± Std (3 Seeds)</td>
                {data.methods.map((m) => (
                  <td
                    key={m.id}
                    className={`px-2 py-2.5 text-right font-mono-num ${
                      m.id === 'bitta_proposal' ? 'text-emerald-400' : 'text-slate-100'
                    }`}
                  >
                    {m.mean.toFixed(2)} ± {m.std.toFixed(2)}
                  </td>
                ))}
                <td className="pl-3 py-2.5 text-right font-mono-num text-emerald-400">
                  {endDelta >= 0 ? '+' : ''}
                  {endDelta.toFixed(2)}
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      </section>

      {/* Sample Inspection Modal */}
      {selectedSample && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          onClick={() => setSelectedSample(null)}
        >
          <div
            className="glass-card w-full max-w-lg rounded-2xl p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4 border-b border-slate-700/70 pb-3">
              <div className="flex items-center gap-3.5">
                <img
                  src={selectedSample.img}
                  alt={samples.classes[selectedSample.gt]}
                  className="pixel-img h-20 w-20 rounded-xl border border-slate-600"
                />
                <div>
                  <span className="text-xs uppercase tracking-wider text-slate-400">
                    Ground Truth Label
                  </span>
                  <h3 className="text-lg font-bold text-slate-50">
                    {samples.classes[selectedSample.gt]}
                  </h3>
                  <p className="font-mono-num text-xs text-slate-400">
                    {currentFrame.corruptionName} · Stream #{selectedSample.streamPos} · Batch{' '}
                    {selectedSample.batchIdx + 1}
                  </p>
                </div>
              </div>
              <button
                type="button"
                aria-label="Close sample modal"
                onClick={() => setSelectedSample(null)}
                className="cursor-pointer rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 space-y-2">
              {data.methods.map((m) => {
                const predIdx = selectedSample.preds[m.id]
                const ok = predIdx === selectedSample.gt
                return (
                  <div
                    key={m.id}
                    className={`flex items-center justify-between rounded-xl border px-3.5 py-2 text-xs ${
                      ok
                        ? 'border-emerald-500/35 bg-emerald-500/10'
                        : 'border-rose-500/25 bg-rose-500/5'
                    }`}
                  >
                    <span className="flex items-center gap-2 font-medium text-slate-200">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: m.color }}
                      />
                      {m.name}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1.5 font-semibold ${
                        ok ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {ok ? <CheckCircle2 className="h-3.5 w-3.5" /> : <XCircle className="h-3.5 w-3.5" />}
                      {samples.classes[predIdx]}
                    </span>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
