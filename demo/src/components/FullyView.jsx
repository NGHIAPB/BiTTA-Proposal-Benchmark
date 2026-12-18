import React, { useEffect, useMemo, useState } from 'react'
import {
  Award,
  CheckCircle2,
  Eye,
  Layers,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  TrendingUp,
  X,
  XCircle,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'

const CATEGORIES = ['All', 'Noise', 'Blur', 'Weather', 'Digital']

export default function FullyView({ data, replay }) {
  const [category, setCategory] = useState('All')

  // Per-corruption online replay state
  const [replayCorrId, setReplayCorrId] = useState('gaussian_noise')
  const [replaySeed, setReplaySeed] = useState('avg')
  const [replayFrame, setReplayFrame] = useState(15)
  const [replayPlaying, setReplayPlaying] = useState(false)
  const [replaySpeed, setReplaySpeed] = useState(2)
  const [replayFilter, setReplayFilter] = useState('wins')
  const [selectedSample, setSelectedSample] = useState(null)

  const filteredCorruptions = useMemo(() => {
    if (category === 'All') return data.corruptions
    return data.corruptions.filter((c) => c.category === category)
  }, [data.corruptions, category])

  const chartData = useMemo(
    () =>
      filteredCorruptions.map((c) => {
        const row = { name: c.shortName, fullName: c.name }
        data.methods.forEach((m) => {
          row[m.id] = data.perCorruption[c.id][m.id].mean
        })
        return row
      }),
    [filteredCorruptions, data.methods, data.perCorruption]
  )

  const propMethod = data.methods.find((m) => m.id === 'bitta_proposal')
  const baseMethod = data.methods.find((m) => m.id === 'bitta_baseline')
  const delta = propMethod.mean - baseMethod.mean

  const replayTimeline = replay?.timelinesByCorruption?.[replayCorrId]?.[replaySeed] || []
  const replayTotalFrames = replayTimeline.length
  const replayCurrent = replayTimeline[Math.min(replayFrame, Math.max(0, replayTotalFrames - 1))]
  const replayChartData = useMemo(() => {
    if (!replay || !replayTimeline.length) return []
    return replayTimeline.slice(0, replayFrame + 1).map((f) => {
      const row = { batch: f.batchIdx + 1, samples: f.samplesProcessed }
      replay.methods.forEach((m) => {
        row[m.id] = f.acc[m.id]
      })
      return row
    })
  }, [replay, replayTimeline, replayFrame])

  const rawReplaySamples = replay?.samplesByCorruption?.[replayCorrId] || []
  const filteredReplaySamples = useMemo(() => {
    if (replayFilter === 'wins') {
      return rawReplaySamples.filter(
        (s) => s.preds.bitta_proposal === s.gt && s.preds.bitta_baseline !== s.gt
      )
    }
    if (replayFilter === 'collapse') {
      return rawReplaySamples.filter(
        (s) => s.preds.bitta_proposal === s.gt && (s.preds.eata !== s.gt || s.preds.tent !== s.gt)
      )
    }
    return rawReplaySamples
  }, [rawReplaySamples, replayFilter])

  useEffect(() => {
    if (!replayPlaying || replayTotalFrames === 0) return undefined
    const delayMs = Math.max(70, Math.round(320 / replaySpeed))
    const timer = setInterval(() => {
      setReplayFrame((prev) => {
        if (prev >= replayTotalFrames - 1) {
          setReplayPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, delayMs)
    return () => clearInterval(timer)
  }, [replayPlaying, replaySpeed, replayTotalFrames])

  const handleToggleReplayPlay = () => {
    if (!replayPlaying && replayFrame >= replayTotalFrames - 1) {
      setReplayFrame(0)
    }
    setReplayPlaying((v) => !v)
  }

  return (
    <div className="space-y-5">
      {/* Top KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="glass-card rounded-2xl border-l-4 border-l-emerald-500 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>BiTTA-Proposal (Best Overall)</span>
            <Award className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 font-mono-num text-3xl font-bold text-emerald-400">
            {propMethod.mean.toFixed(2)}%
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            ± {propMethod.std.toFixed(2)}% across 3 seeds
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Δ vs Original BiTTA</span>
            <TrendingUp className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 font-mono-num text-3xl font-bold text-emerald-400">
            +{delta.toFixed(2)}%
          </div>
          <p className="mt-1 font-mono-num text-xs text-slate-400">
            Original BiTTA: {baseMethod.mean.toFixed(2)} ± {baseMethod.std.toFixed(2)}%
          </p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>TENT* / SAR* / SimATTA</span>
            <Layers className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 font-mono-num text-lg font-semibold text-slate-100">
            58.92% / 57.57% / 53.78%
          </div>
          <p className="mt-1 text-xs text-slate-400">Binary-feedback baselines</p>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>MEMO (No Feedback) / EATA*</span>
            <Layers className="h-4 w-4 text-teal-400" />
          </div>
          <div className="mt-2 font-mono-num text-lg font-semibold text-slate-100">
            <span className="text-teal-300">34.18%</span> /{' '}
            <span className="text-rose-400">23.80%</span>
          </div>
          <p className="mt-1 text-xs text-slate-400">Episodic resets per image (MEMO)</p>
        </div>
      </section>

      {/* Grouped Bar Chart */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Fully TTA — All 7 Methods Comparison per Corruption (Reset Every Domain)
            </h2>
            <p className="text-xs text-slate-400">
              Each corruption starts independently from the clean source checkpoint
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`cursor-pointer rounded-lg border px-3 py-1 text-xs font-medium transition ${
                  category === cat
                    ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-300'
                    : 'border-slate-700/80 bg-slate-800/50 text-slate-300 hover:bg-slate-700/60'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        <div className="h-[360px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 12, left: -10, bottom: 8 }}>
              <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
              <XAxis dataKey="name" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
              <YAxis
                domain={[0, 85]}
                stroke="#64748B"
                tick={{ fill: '#94A3B8', fontSize: 11 }}
                tickFormatter={(v) => `${v}%`}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0F172A',
                  borderColor: '#475569',
                  borderRadius: '12px',
                  fontSize: '12px',
                }}
                formatter={(v) => [`${Number(v).toFixed(2)}%`]}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              {data.methods.map((m) => (
                <Bar key={m.id} dataKey={m.id} name={m.name} fill={m.color} radius={[3, 3, 0, 0]} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Complete 15x7 Table */}
      <section className="glass-card rounded-2xl p-4 sm:p-5">
        <h2 className="mb-3 text-base font-semibold text-slate-100">
          Fully TTA Complete Matrix (7 Methods × 15 Corruptions, 3-Seed Mean %)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[820px] text-left text-xs">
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
              {filteredCorruptions.map((c, idx) => {
                const row = data.perCorruption[c.id]
                const vals = data.methods.map((m) => row[m.id].mean)
                const maxVal = Math.max(...vals)
                const d = row.bitta_proposal.mean - row.bitta_baseline.mean
                return (
                  <tr key={c.id} className="transition hover:bg-slate-800/50">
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
                        d >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {d >= 0 ? '+' : ''}
                      {d.toFixed(2)}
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
                <td className="pl-3 py-2.5 text-right font-mono-num text-emerald-400">+0.38</td>
              </tr>
            </tfoot>
          </table>
        </div>
      </section>

      {/* Per-Corruption Online Replay Stream */}
      {replay && (
        <section className="glass-card rounded-2xl p-4 sm:p-5 space-y-4">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Per-Corruption Online Replay Stream (CIFAR-100-C Fully TTA)
              </h2>
              <p className="text-xs text-slate-400">
                Inspect batch-by-batch online adaptation (156 batches, source checkpoint + Platt reset) and authentic sample predictions
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {[
                { id: 'avg', label: '3-Seed Mean' },
                { id: 'seed0', label: 'Seed 0' },
                { id: 'seed1', label: 'Seed 1' },
                { id: 'seed2', label: 'Seed 2' },
              ].map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => setReplaySeed(s.id)}
                  className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                    replaySeed === s.id
                      ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-300'
                      : 'border-slate-700/80 bg-slate-800/50 text-slate-300 hover:bg-slate-700/60'
                  }`}
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          {/* Corruption selector pills */}
          <div className="flex flex-wrap gap-1.5">
            {data.corruptions.map((c, idx) => (
              <button
                key={c.id}
                type="button"
                onClick={() => {
                  setReplayPlaying(false)
                  setReplayCorrId(c.id)
                  setReplayFrame(replayTotalFrames - 1)
                }}
                className={`cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                  replayCorrId === c.id
                    ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                    : 'border-slate-800 bg-slate-900/50 text-slate-400 hover:text-slate-200'
                }`}
              >
                <span className="font-mono-num mr-1 opacity-70">{idx + 1}.</span>
                {c.shortName}
              </button>
            ))}
          </div>

          {/* Playback Controls */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-700/60 bg-slate-900/50 p-3">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleToggleReplayPlay}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
              >
                {replayPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {replayPlaying
                  ? 'Pause Domain'
                  : replayFrame >= replayTotalFrames - 1
                  ? 'Replay Domain'
                  : 'Play Domain'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setReplayPlaying(false)
                  setReplayFrame(0)
                }}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Domain
              </button>
              <div className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-0.5">
                {[1, 2, 4, 8].map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => setReplaySpeed(sp)}
                    className={`cursor-pointer rounded px-2 py-0.5 font-mono-num text-[11px] ${
                      replaySpeed === sp ? 'bg-slate-700 text-white' : 'text-slate-400'
                    }`}
                  >
                    {sp}x
                  </button>
                ))}
              </div>
            </div>

            {replayCurrent && (
              <div className="font-mono-num text-xs text-slate-300">
                Batch {replayCurrent.batchIdx + 1}/156 · Proposal:{' '}
                <span className="font-bold text-emerald-400">
                  {replayCurrent.acc.bitta_proposal.toFixed(2)}%
                </span>{' '}
                vs Orig:{' '}
                <span className="font-semibold text-sky-300">
                  {replayCurrent.acc.bitta_baseline.toFixed(2)}%
                </span>
              </div>
            )}
          </div>

          <input
            type="range"
            aria-label="Fully TTA domain scrubber"
            min={0}
            max={Math.max(0, replayTotalFrames - 1)}
            value={replayFrame}
            onChange={(e) => {
              setReplayPlaying(false)
              setReplayFrame(Number(e.target.value))
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-700 accent-emerald-500"
          />

          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={replayChartData} margin={{ top: 8, right: 14, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
                <XAxis dataKey="batch" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <YAxis
                  domain={[0, 85]}
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  tickFormatter={(v) => `${v}%`}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    borderColor: '#475569',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                  formatter={(v) => [`${Number(v).toFixed(2)}%`]}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                {replay.methods.map((m) => (
                  <Line
                    key={m.id}
                    type="monotone"
                    dataKey={m.id}
                    name={m.name}
                    stroke={m.color}
                    strokeWidth={m.id === 'bitta_proposal' ? 2.8 : 1.7}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Sample Gallery for Selected Corruption */}
          <div className="border-t border-slate-700/60 pt-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-200">
                Authentic Samples (Seed 0, Fully TTA)
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <SlidersHorizontal className="mr-1 h-3.5 w-3.5 text-slate-400" />
                {[
                  { id: 'wins', label: 'Proposal Wins (Fully)' },
                  { id: 'collapse', label: 'EATA*/TENT* Fails' },
                  { id: 'all', label: 'All Domain Samples' },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setReplayFilter(f.id)}
                    className={`cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                      replayFilter === f.id
                        ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-300'
                        : 'border-slate-700/80 bg-slate-800/50 text-slate-300 hover:bg-slate-700/60'
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {filteredReplaySamples.slice(0, 8).map((item) => {
                const gtName = replay.classes[item.gt]
                const propName = replay.classes[item.preds.bitta_proposal]
                const baseName = replay.classes[item.preds.bitta_baseline]
                const propOk = item.preds.bitta_proposal === item.gt
                const baseOk = item.preds.bitta_baseline === item.gt
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setSelectedSample(item)}
                    className="group cursor-pointer rounded-xl border border-slate-700/70 bg-slate-900/65 p-3 text-left transition hover:border-emerald-400/50 hover:bg-slate-800/80"
                  >
                    <div className="flex items-start gap-3">
                      <img
                        src={item.img}
                        alt={`Fully ${gtName}`}
                        className="pixel-img h-14 w-14 shrink-0 rounded-lg border border-slate-600/80 object-cover"
                      />
                      <div className="min-w-0 flex-1 text-[11px]">
                        <div className="flex items-center justify-between gap-1">
                          <span className="truncate font-semibold text-slate-100">GT: {gtName}</span>
                          <Eye className="h-3.5 w-3.5 shrink-0 text-slate-500 group-hover:text-emerald-300" />
                        </div>
                        <div className={`mt-1 truncate ${propOk ? 'text-emerald-400' : 'text-rose-400'}`}>
                          Prop: {propName}
                        </div>
                        <div className={`truncate ${baseOk ? 'text-sky-300' : 'text-rose-400'}`}>
                          Orig: {baseName}
                        </div>
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          </div>
        </section>
      )}

      {selectedSample && replay && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          onClick={() => setSelectedSample(null)}
        >
          <div
            className="glass-card w-full max-w-md rounded-2xl p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3 border-b border-slate-700/70 pb-3">
              <div className="flex items-center gap-3">
                <img
                  src={selectedSample.img}
                  alt={replay.classes[selectedSample.gt]}
                  className="pixel-img h-16 w-16 rounded-xl border border-slate-600"
                />
                <div>
                  <span className="text-xs uppercase text-slate-400">Ground Truth</span>
                  <h3 className="text-base font-bold text-slate-50">
                    {replay.classes[selectedSample.gt]}
                  </h3>
                  <p className="font-mono-num text-xs text-slate-400">
                    {replayCorrId} · Batch {selectedSample.batchIdx + 1}
                  </p>
                </div>
              </div>
              <button
                type="button"
                aria-label="Close fully sample modal"
                onClick={() => setSelectedSample(null)}
                className="cursor-pointer rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="mt-3 space-y-1.5">
              {replay.methods.map((m) => {
                const ok = selectedSample.preds[m.id] === selectedSample.gt
                return (
                  <div
                    key={m.id}
                    className={`flex items-center justify-between rounded-lg border px-3 py-1.5 text-xs ${
                      ok ? 'border-emerald-500/35 bg-emerald-500/10' : 'border-rose-500/25 bg-rose-500/5'
                    }`}
                  >
                    <span className="text-slate-200">{m.name}</span>
                    <span className={`inline-flex items-center gap-1 font-semibold ${ok ? 'text-emerald-300' : 'text-rose-300'}`}>
                      {ok ? <CheckCircle2 className="h-3.5 w-3.5" /> : <XCircle className="h-3.5 w-3.5" />}
                      {replay.classes[selectedSample.preds[m.id]]}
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
