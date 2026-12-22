import React from 'react'
import { Activity, Layers, Database, ShieldCheck, Radio, ClipboardCheck } from 'lucide-react'

export default function Header({ activeTab, onTabChange }) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-700/60 bg-[#0F172A]/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-emerald-400/30 bg-emerald-500/15 text-emerald-400 shadow-inner">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-slate-50 sm:text-xl">
                BiTTA-Proposal
              </h1>
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono-num text-[11px] font-medium text-emerald-300">
                <ShieldCheck className="h-3 w-3" />
                Verified Log Replay · Severity 5
              </span>
            </div>
            <p className="text-xs text-slate-400 sm:text-sm">
              Test-Time Adaptation Benchmark
            </p>
          </div>
        </div>

        <nav
          aria-label="Evaluation Setting Switcher"
          className="flex flex-wrap items-center gap-1.5 self-start rounded-xl border border-slate-700/70 bg-slate-900/80 p-1 lg:self-auto"
        >
          <button
            type="button"
            onClick={() => onTabChange('continuous')}
            className={`inline-flex cursor-pointer items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-white sm:text-sm ${
              activeTab === 'continuous'
                ? 'bg-emerald-500 text-slate-950 shadow-sm shadow-emerald-500/30'
                : 'text-slate-300 hover:bg-slate-800 hover:text-white'
            }`}
          >
            <Activity className="h-4 w-4" />
            Continuous Shift (6 Methods)
          </button>

          <button
            type="button"
            onClick={() => onTabChange('fully')}
            className={`inline-flex cursor-pointer items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-white sm:text-sm ${
              activeTab === 'fully'
                ? 'bg-emerald-500 text-slate-950 shadow-sm shadow-emerald-500/30'
                : 'text-slate-300 hover:bg-slate-800 hover:text-white'
            }`}
          >
            <Layers className="h-4 w-4" />
            Fully TTA (7 Methods)
          </button>

          <button
            type="button"
            onClick={() => onTabChange('live')}
            className={`inline-flex cursor-pointer items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-white sm:text-sm ${
              activeTab === 'live'
                ? 'bg-emerald-500 text-slate-950 shadow-sm shadow-emerald-500/30'
                : 'text-slate-300 hover:bg-slate-800 hover:text-white'
            }`}
          >
            <Radio className="h-4 w-4" />
            <span>Live GPU Stream</span>
            <span
              aria-hidden="true"
              className={`h-2 w-2 rounded-full ${
                activeTab === 'live' ? 'bg-slate-950 animate-pulse' : 'bg-emerald-400 animate-pulse'
              }`}
            />
          </button>

          <button
            type="button"
            aria-label="Kiểm chứng tiêu chí đánh giá"
            onClick={() => onTabChange('verify')}
            className={`inline-flex cursor-pointer items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-white sm:text-sm ${
              activeTab === 'verify'
                ? 'bg-emerald-500 text-slate-950 shadow-sm shadow-emerald-500/30'
                : 'text-slate-300 hover:bg-slate-800 hover:text-white'
            }`}
          >
            <ClipboardCheck className="h-4 w-4" />
            <span>Kiểm chứng</span>
          </button>
        </nav>

        <div className="hidden items-center gap-2 rounded-lg border border-slate-700/60 bg-slate-800/50 px-3 py-1.5 text-xs text-slate-300 xl:flex">
          <Database className="h-3.5 w-3.5 text-sky-400" />
          <span>15 Corruptions · 3 Seeds · Authentic Predictions</span>
        </div>
      </div>
    </header>
  )
}
