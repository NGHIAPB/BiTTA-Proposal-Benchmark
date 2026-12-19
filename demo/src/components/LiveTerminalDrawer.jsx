import React, { useEffect, useRef, useState } from 'react'
import {
  Check,
  Copy,
  Maximize2,
  Minimize2,
  Terminal,
  Trash2,
  X,
} from 'lucide-react'

const LEVEL_STYLES = {
  info: {
    label: 'INFO',
    badge: 'border-sky-500/35 bg-sky-500/15 text-sky-300',
    text: 'text-slate-200',
  },
  load: {
    label: 'LOAD',
    badge: 'border-amber-500/35 bg-amber-500/15 text-amber-300',
    text: 'text-amber-100/95',
  },
  batch: {
    label: 'BATCH',
    badge: 'border-indigo-500/35 bg-indigo-500/15 text-indigo-300',
    text: 'text-slate-300',
  },
  ok: {
    label: 'OK',
    badge: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    text: 'text-emerald-200',
  },
  err: {
    label: 'ERR',
    badge: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    text: 'text-rose-200',
  },
}

function formatClock(ts) {
  if (!ts) return '--:--:--'
  const date = new Date(ts)
  if (Number.isNaN(date.getTime())) return '--:--:--'
  return date.toLocaleTimeString('en-GB', { hour12: false })
}

export default function LiveTerminalDrawer({
  open,
  onClose,
  logs,
  onClear,
  isRunning,
  currentPhase,
}) {
  const [expanded, setExpanded] = useState(false)
  const [autoScroll, setAutoScroll] = useState(true)
  const [copied, setCopied] = useState(false)
  const scrollRef = useRef(null)
  const copyTimerRef = useRef(null)

  useEffect(() => {
    if (!open || !autoScroll) return
    const el = scrollRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }, [open, autoScroll, logs])

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current)
      }
    }
  }, [])

  if (!open) return null

  async function handleCopy() {
    const plainText = logs
      .map((entry) => {
        const meta = LEVEL_STYLES[entry.level] || LEVEL_STYLES.info
        return `[${formatClock(entry.ts)}] [${meta.label}] ${entry.message}`
      })
      .join('\n')
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(plainText)
      }
      setCopied(true)
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      copyTimerRef.current = setTimeout(() => setCopied(false), 1800)
    } catch {
      // Ignore clipboard permission errors in restricted browsers
    }
  }

  return (
    <aside
      data-testid="live-terminal-drawer"
      aria-label="Live Pipeline Terminal"
      className={`fixed inset-x-0 bottom-0 z-50 flex flex-col border-t border-slate-700/70 bg-slate-950/92 shadow-2xl shadow-black/70 backdrop-blur-md transition-[height] duration-200 ${
        expanded ? 'h-[52vh]' : 'h-[260px]'
      }`}
    >
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-900/75 px-3.5 py-2 sm:px-5">
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="relative flex h-2.5 w-2.5 shrink-0">
            {isRunning && (
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
            )}
            <span
              className={`relative inline-flex h-2.5 w-2.5 rounded-full ${
                isRunning ? 'bg-emerald-400' : 'bg-slate-500'
              }`}
            />
          </span>
          <Terminal className="h-4 w-4 shrink-0 text-emerald-400" />
          <span className="text-xs font-semibold tracking-wide text-slate-100 sm:text-sm">
            Live Pipeline Terminal
          </span>
          <span className="rounded-full border border-slate-700/80 bg-slate-950/70 px-2 py-0.5 font-mono-num text-[11px] text-slate-400">
            {logs.length} {logs.length === 1 ? 'line' : 'lines'}
          </span>
          {isRunning && currentPhase?.message && (
            <span className="hidden truncate rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-mono-num text-[11px] text-amber-200 lg:inline-block lg:max-w-[380px]">
              {currentPhase.message}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <label className="mr-1 inline-flex cursor-pointer select-none items-center gap-1.5 rounded-lg border border-slate-700/70 bg-slate-900/60 px-2 py-1 text-[11px] text-slate-300 transition hover:bg-slate-800">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
              className="h-3 w-3 rounded accent-emerald-500"
            />
            Auto-scroll
          </label>
          <button
            type="button"
            onClick={handleCopy}
            disabled={logs.length === 0}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700/70 bg-slate-900/60 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-400" />
                Copied
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                Copy
              </>
            )}
          </button>
          <button
            type="button"
            onClick={onClear}
            disabled={logs.length === 0}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700/70 bg-slate-900/60 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition hover:bg-slate-800 hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            title={expanded ? 'Restore height' : 'Expand terminal'}
            aria-label={expanded ? 'Restore height' : 'Expand terminal'}
            className="inline-flex cursor-pointer items-center rounded-lg border border-slate-700/70 bg-slate-900/60 p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-white"
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={onClose}
            title="Close terminal"
            aria-label="Close terminal"
            className="inline-flex cursor-pointer items-center rounded-lg border border-slate-700/70 bg-slate-900/60 p-1.5 text-slate-300 transition hover:border-rose-500/40 hover:bg-rose-500/15 hover:text-rose-200"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Log stream body */}
      <div
        ref={scrollRef}
        className="font-mono-num flex-1 overflow-y-auto px-3.5 py-2.5 text-[11px] leading-relaxed sm:px-5 sm:text-xs"
      >
        {logs.length === 0 ? (
          <div className="flex h-full items-center justify-center text-slate-500">
            No pipeline logs yet. Check health, auto-detect backend, or click Start Live Run.
          </div>
        ) : (
          <div className="space-y-1">
            {logs.map((entry) => {
              const style = LEVEL_STYLES[entry.level] || LEVEL_STYLES.info
              return (
                <div
                  key={entry.id}
                  className="flex items-start gap-2.5 rounded px-1.5 py-0.5 hover:bg-slate-900/70"
                >
                  <span className="shrink-0 select-none text-slate-500">
                    [{formatClock(entry.ts)}]
                  </span>
                  <span
                    className={`w-[54px] shrink-0 rounded border px-1 py-0 text-center text-[10px] font-semibold tracking-wider ${style.badge}`}
                  >
                    {style.label}
                  </span>
                  <span className={`min-w-0 break-words whitespace-pre-wrap ${style.text}`}>
                    {entry.message}
                  </span>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </aside>
  )
}
