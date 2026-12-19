import React, { useMemo, useState } from 'react'
import { Download, Layers, Table2, Trash2 } from 'lucide-react'

function escapeCsvCell(val) {
  if (val == null) return ''
  const str = String(val)
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`
  }
  return str
}

function triggerDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function formatDelta(val) {
  if (val == null || Number.isNaN(val)) return '—'
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}%`
}

function deltaClass(val) {
  if (val == null || Number.isNaN(val)) return 'text-slate-400'
  if (val > 0) return 'text-emerald-400'
  if (val < 0) return 'text-rose-400'
  return 'text-slate-300'
}

export default function LiveResultsSummary({
  runHistory,
  activeRunPreview,
  selectedRunId,
  onSelectRun,
  onClearHistory,
}) {
  const [datasetFilter, setDatasetFilter] = useState('all')
  const [seedFilter, setSeedFilter] = useState('all')

  const allRuns = useMemo(() => {
    const list = []
    if (activeRunPreview) {
      list.push(activeRunPreview)
    }
    for (const r of runHistory) {
      list.push(r)
    }
    return list
  }, [activeRunPreview, runHistory])

  const datasetOptions = useMemo(() => {
    const seen = new Map()
    for (const r of allRuns) {
      if (!seen.has(r.datasetId)) {
        seen.set(r.datasetId, r.datasetName)
      }
    }
    return Array.from(seen.entries())
  }, [allRuns])

  const seedOptions = useMemo(() => {
    return Array.from(new Set(allRuns.map((r) => String(r.seed)))).sort()
  }, [allRuns])

  const filteredRuns = useMemo(() => {
    return allRuns.filter((r) => {
      if (datasetFilter !== 'all' && r.datasetId !== datasetFilter) return false
      if (seedFilter !== 'all' && String(r.seed) !== seedFilter) return false
      return true
    })
  }, [allRuns, datasetFilter, seedFilter])

  const effectiveSelectedRun = useMemo(() => {
    if (selectedRunId) {
      const found = filteredRuns.find((r) => r.id === selectedRunId)
      if (found) return found
      const foundAll = allRuns.find((r) => r.id === selectedRunId)
      if (foundAll) return foundAll
    }
    return filteredRuns[0] || allRuns[0] || null
  }, [allRuns, filteredRuns, selectedRunId])

  if (allRuns.length === 0) {
    return (
      <section
        data-testid="live-results-summary"
        className="glass-card rounded-2xl p-4 sm:p-5"
      >
        <div className="flex items-center gap-2">
          <Table2 className="h-4 w-4 text-emerald-400" />
          <h3 className="text-sm font-semibold text-slate-100 sm:text-base">
            Live Run Summary (Overview → Per-Domain Breakdown)
          </h3>
        </div>
        <p className="mt-2 rounded-xl border border-dashed border-slate-700/80 px-4 py-6 text-center text-xs text-slate-400">
          Completed and active live runs will appear here with per-domain metrics and CSV/JSON export.
        </p>
      </section>
    )
  }

  function handleExportRunJson(run) {
    if (!run) return
    const slug = `${run.datasetId}_seed${run.seed}_${run.setting.toLowerCase().replace(/\s+/g, '_')}`
    triggerDownload(
      JSON.stringify(run, null, 2),
      `bitta_live_${slug}.json`,
      'application/json;charset=utf-8'
    )
  }

  function handleExportRunCsv(run) {
    if (!run) return
    const header = [
      'run_id',
      'timestamp',
      'dataset',
      'setting',
      'seed',
      'device',
      'domain',
      'batches',
      'images',
      'proposal_domain_acc',
      'baseline_domain_acc',
      'delta_domain',
      'proposal_cum_acc',
      'baseline_cum_acc',
      'delta_cum',
    ]
    const rows = (run.domains || []).map((d) => [
      run.id,
      run.timestamp,
      run.datasetName,
      run.setting,
      run.seed,
      run.device,
      d.domainName,
      d.batches,
      d.images,
      d.proposalDomainAcc != null ? d.proposalDomainAcc.toFixed(2) : '',
      d.baselineDomainAcc != null ? d.baselineDomainAcc.toFixed(2) : '',
      d.deltaDomain != null ? d.deltaDomain.toFixed(2) : '',
      d.proposalCumAcc != null ? d.proposalCumAcc.toFixed(2) : '',
      d.baselineCumAcc != null ? d.baselineCumAcc.toFixed(2) : '',
      d.deltaCum != null ? d.deltaCum.toFixed(2) : '',
    ])
    const csv = [header, ...rows].map((row) => row.map(escapeCsvCell).join(',')).join('\n')
    const slug = `${run.datasetId}_seed${run.seed}_${run.setting.toLowerCase().replace(/\s+/g, '_')}`
    triggerDownload(csv, `bitta_live_${slug}.csv`, 'text/csv;charset=utf-8')
  }

  function handleExportAllJson() {
    triggerDownload(
      JSON.stringify(runHistory, null, 2),
      'bitta_live_all_runs.json',
      'application/json;charset=utf-8'
    )
  }

  function handleExportAllCsv() {
    const header = [
      'run_id',
      'timestamp',
      'dataset',
      'setting',
      'seed',
      'device',
      'domains_count',
      'total_images',
      'proposal_final_acc',
      'baseline_final_acc',
      'delta_final',
      'elapsed_s',
    ]
    const rows = runHistory.map((r) => [
      r.id,
      r.timestamp,
      r.datasetName,
      r.setting,
      r.seed,
      r.device,
      r.domains?.length || 0,
      r.totalImages,
      r.proposalFinal != null ? r.proposalFinal.toFixed(2) : '',
      r.baselineFinal != null ? r.baselineFinal.toFixed(2) : '',
      r.deltaFinal != null ? r.deltaFinal.toFixed(2) : '',
      r.elapsedS != null ? r.elapsedS.toFixed(2) : '',
    ])
    const csv = [header, ...rows].map((row) => row.map(escapeCsvCell).join(',')).join('\n')
    triggerDownload(csv, 'bitta_live_all_runs.csv', 'text/csv;charset=utf-8')
  }

  return (
    <section
      data-testid="live-results-summary"
      className="glass-card space-y-5 rounded-2xl p-4 sm:p-5"
    >
      {/* Level 1: Multi-run overview */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div>
            <div className="flex items-center gap-2">
              <Table2 className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-slate-100 sm:text-base">
                Multi-Run Overview (Dataset × Seed × Setting)
              </h3>
            </div>
            <p className="text-xs text-slate-400">
              Select any run row to inspect per-domain / corruption accuracy below. Saved locally ({runHistory.length}/25 runs).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {datasetOptions.length > 1 && (
              <select
                aria-label="Filter by dataset"
                value={datasetFilter}
                onChange={(e) => setDatasetFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 focus:border-emerald-400 focus:outline-none"
              >
                <option value="all">All Datasets</option>
                {datasetOptions.map(([id, name]) => (
                  <option key={id} value={id}>
                    {name}
                  </option>
                ))}
              </select>
            )}
            {seedOptions.length > 1 && (
              <select
                aria-label="Filter by seed"
                value={seedFilter}
                onChange={(e) => setSeedFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 focus:border-emerald-400 focus:outline-none"
              >
                <option value="all">All Seeds</option>
                {seedOptions.map((s) => (
                  <option key={s} value={s}>
                    Seed {s}
                  </option>
                ))}
              </select>
            )}
            {runHistory.length > 0 && (
              <>
                <button
                  type="button"
                  onClick={handleExportAllCsv}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5 text-sky-400" />
                  Export All CSV
                </button>
                <button
                  type="button"
                  onClick={handleExportAllJson}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5 text-emerald-400" />
                  Export All JSON
                </button>
                <button
                  type="button"
                  onClick={onClearHistory}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear History
                </button>
              </>
            )}
          </div>
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-700/70">
          <table className="w-full min-w-[700px] text-left text-xs">
            <thead className="border-b border-slate-700/70 bg-slate-900/85 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Dataset</th>
                <th className="px-3 py-2.5">Setting</th>
                <th className="px-3 py-2.5">Seed</th>
                <th className="px-3 py-2.5 text-right">Domains</th>
                <th className="px-3 py-2.5 text-right">Images</th>
                <th className="px-3 py-2.5 text-right">BiTTA-Proposal</th>
                <th className="px-3 py-2.5 text-right">BiTTA (Orig)</th>
                <th className="px-3 py-2.5 text-right">Δ</th>
                <th className="px-3 py-2.5 text-right">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 font-mono-num">
              {filteredRuns.map((run) => {
                const isSelected = effectiveSelectedRun?.id === run.id
                return (
                  <tr
                    key={run.id}
                    onClick={() => onSelectRun(run.id)}
                    className={`cursor-pointer transition ${
                      isSelected
                        ? 'bg-emerald-500/12 text-slate-100'
                        : 'bg-slate-950/40 text-slate-300 hover:bg-slate-900/70'
                    }`}
                  >
                    <td className="px-3 py-2 font-sans font-medium text-slate-100">
                      <span className="inline-flex items-center gap-2">
                        {run.inProgress && (
                          <span className="inline-flex h-2 w-2 animate-pulse rounded-full bg-amber-400" />
                        )}
                        {run.datasetName}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-sans text-slate-300">{run.setting}</td>
                    <td className="px-3 py-2 text-slate-300">{run.seed}</td>
                    <td className="px-3 py-2 text-right text-slate-300">
                      {run.domains?.length || 0}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-300">
                      {run.totalImages.toLocaleString()}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-emerald-300">
                      {run.proposalFinal != null ? `${run.proposalFinal.toFixed(2)}%` : '—'}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-sky-300">
                      {run.baselineFinal != null ? `${run.baselineFinal.toFixed(2)}%` : '—'}
                    </td>
                    <td className={`px-3 py-2 text-right font-bold ${deltaClass(run.deltaFinal)}`}>
                      {formatDelta(run.deltaFinal)}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-400">
                      {run.elapsedS != null ? `${run.elapsedS.toFixed(1)}s` : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Level 2: Per-domain / corruption drill-down */}
      {effectiveSelectedRun && (
        <div className="space-y-3 border-t border-slate-700/60 pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <Layers className="h-4 w-4 text-sky-400" />
                <h4 className="text-sm font-semibold text-slate-100">
                  Per-Domain Breakdown
                  {effectiveSelectedRun.inProgress && (
                    <span className="ml-2 rounded-full border border-amber-500/35 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-amber-300">
                      Live
                    </span>
                  )}
                </h4>
              </div>
              <p className="font-mono-num text-[11px] text-slate-400">
                {effectiveSelectedRun.datasetName} · {effectiveSelectedRun.setting} · Seed{' '}
                {effectiveSelectedRun.seed} · {effectiveSelectedRun.device} ·{' '}
                {effectiveSelectedRun.elapsedS != null
                  ? `${effectiveSelectedRun.elapsedS.toFixed(1)}s`
                  : '—'}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => handleExportRunCsv(effectiveSelectedRun)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/20"
              >
                <Download className="h-3.5 w-3.5" />
                Export Run CSV
              </button>
              <button
                type="button"
                onClick={() => handleExportRunJson(effectiveSelectedRun)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/20"
              >
                <Download className="h-3.5 w-3.5" />
                Export Run JSON
              </button>
            </div>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-700/70">
            <table className="w-full min-w-[760px] text-left text-xs">
              <thead className="border-b border-slate-700/70 bg-slate-900/85 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3 py-2.5">Domain / Corruption</th>
                  <th className="px-3 py-2.5 text-right">Batches</th>
                  <th className="px-3 py-2.5 text-right">Images</th>
                  <th className="px-3 py-2.5 text-right">Proposal (Domain)</th>
                  <th className="px-3 py-2.5 text-right">Orig (Domain)</th>
                  <th className="px-3 py-2.5 text-right">Δ Domain</th>
                  <th className="px-3 py-2.5 text-right">Proposal (Cum)</th>
                  <th className="px-3 py-2.5 text-right">Orig (Cum)</th>
                  <th className="px-3 py-2.5 text-right">Δ Cum</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono-num">
                {(effectiveSelectedRun.domains || []).map((d) => (
                  <tr
                    key={d.domainId}
                    className="bg-slate-950/40 text-slate-300 transition hover:bg-slate-900/70"
                  >
                    <td className="px-3 py-2 font-sans font-medium text-slate-100">
                      {d.domainName}
                    </td>
                    <td className="px-3 py-2 text-right">{d.batches}</td>
                    <td className="px-3 py-2 text-right">{d.images.toLocaleString()}</td>
                    <td className="px-3 py-2 text-right text-emerald-300">
                      {d.proposalDomainAcc != null ? `${d.proposalDomainAcc.toFixed(2)}%` : '—'}
                    </td>
                    <td className="px-3 py-2 text-right text-sky-300">
                      {d.baselineDomainAcc != null ? `${d.baselineDomainAcc.toFixed(2)}%` : '—'}
                    </td>
                    <td className={`px-3 py-2 text-right font-semibold ${deltaClass(d.deltaDomain)}`}>
                      {formatDelta(d.deltaDomain)}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-emerald-300">
                      {d.proposalCumAcc != null ? `${d.proposalCumAcc.toFixed(2)}%` : '—'}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-sky-300">
                      {d.baselineCumAcc != null ? `${d.baselineCumAcc.toFixed(2)}%` : '—'}
                    </td>
                    <td className={`px-3 py-2 text-right font-bold ${deltaClass(d.deltaCum)}`}>
                      {formatDelta(d.deltaCum)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  )
}
