import React, { useMemo, useState } from 'react'
import { Award, Layers, TrendingUp } from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'

const CATEGORIES = ['All', 'Noise', 'Blur', 'Weather', 'Digital']

export default function FullyView({ data }) {
  const [category, setCategory] = useState('All')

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
    </div>
  )
}
