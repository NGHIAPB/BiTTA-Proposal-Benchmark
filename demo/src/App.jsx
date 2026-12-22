import React, { useEffect, useRef, useState } from 'react'
import Header from './components/Header'
import ContinuousView from './components/ContinuousView'
import FullyView from './components/FullyView'
import LiveView from './components/LiveView'
import VerificationView from './components/VerificationView'

const ADMIN_NOTIFIED_KEY = 'bitta_admin_notified_v1'
const DEFAULT_POLL_MS = 8000

export default function App() {
  const [activeTab, setActiveTab] = useState(() => {
    try {
      const params = new URLSearchParams(window.location.search)
      if (params.get('tab') === 'verify') {
        return 'verify'
      }
      if (params.get('tab') === 'live' || params.get('backend') || params.get('gist')) {
        return 'live'
      }
    } catch {
      // Ignore invalid URL search
    }
    return 'continuous'
  })
  const [bundle, setBundle] = useState(null)
  const [error, setError] = useState(null)
  const [backendGate, setBackendGate] = useState({
    configured: false,
    checking: true,
    online: false,
    backendUrl: '',
    health: null,
  })
  const activeTabRef = useRef(activeTab)
  activeTabRef.current = activeTab
  const notifyApiAvailableRef = useRef(null) // null=unknown, true=available, false=missing (e.g. local preview)

  useEffect(() => {
    let params
    try {
      params = new URLSearchParams(window.location.search)
    } catch {
      params = null
    }

    const hasMagicBackend = Boolean(params?.get('backend'))
    const gistParam = String(params?.get('gist') || '').trim()

    if (hasMagicBackend) {
      setBackendGate({
        configured: false,
        checking: false,
        online: false,
        backendUrl: '',
        health: null,
      })
      return
    }

    let cancelled = false
    let pollTimer = null
    const pollMs =
      typeof window !== 'undefined' && Number(window.__BITTA_POLL_MS__) > 0
        ? Number(window.__BITTA_POLL_MS__)
        : DEFAULT_POLL_MS

    const statusUrl = gistParam
      ? `/api/backend-status?gist=${encodeURIComponent(gistParam)}`
      : '/api/backend-status'

    async function checkStatus(isInitial) {
      try {
        const res = await fetch(statusUrl, { cache: 'no-store' })
        const contentType = res.headers.get('content-type') || ''
        if (!res.ok || !contentType.includes('application/json')) {
          notifyApiAvailableRef.current = false
          if (!cancelled && isInitial) {
            setBackendGate({
              configured: false,
              checking: false,
              online: false,
              backendUrl: '',
              health: null,
            })
          }
          return
        }

        notifyApiAvailableRef.current = true
        const data = await res.json()
        if (cancelled) return

        const configured = Boolean(data?.configured)
        const online = Boolean(data?.online)
        const backendUrl = String(data?.backend_url || '').trim()
        const health = data?.health || null

        setBackendGate({
          configured,
          checking: false,
          online,
          backendUrl,
          health,
        })

        if (configured && !online) {
          pollTimer = setTimeout(() => checkStatus(false), pollMs)
        }
      } catch {
        notifyApiAvailableRef.current = false
        if (!cancelled && isInitial) {
          setBackendGate({
            configured: false,
            checking: false,
            online: false,
            backendUrl: '',
            health: null,
          })
        }
      }
    }

    checkStatus(true)

    return () => {
      cancelled = true
      if (pollTimer) clearTimeout(pollTimer)
    }
  }, [])

  // Notify admin on the visitor's first interaction anywhere in the app (once per session)
  useEffect(() => {
    let isAdmin = false
    try {
      isAdmin = new URLSearchParams(window.location.search).get('admin') === '1'
    } catch {
      isAdmin = false
    }
    if (isAdmin) return

    try {
      if (sessionStorage.getItem(ADMIN_NOTIFIED_KEY) === '1') return
    } catch {
      // Ignore sessionStorage restrictions
    }

    const events = ['pointerdown', 'click', 'keydown', 'touchstart']
    const listenerOpts = { capture: true, passive: true }
    let triggered = false

    function cleanup() {
      for (const evt of events) {
        window.removeEventListener(evt, onFirstInteraction, listenerOpts)
      }
    }

    function onFirstInteraction(ev) {
      if (triggered) return
      triggered = true
      cleanup()
      if (notifyApiAvailableRef.current === false) return
      try {
        if (sessionStorage.getItem(ADMIN_NOTIFIED_KEY) === '1') return
        sessionStorage.setItem(ADMIN_NOTIFIED_KEY, '1')
      } catch {
        // Ignore sessionStorage restrictions
      }
      fetch('/api/notify-admin', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: window.location.href,
          activeTab: activeTabRef.current,
          interaction: ev?.type || 'interaction',
        }),
      }).catch(() => {
        // Swallow network/404 errors silently
      })
    }

    for (const evt of events) {
      window.addEventListener(evt, onFirstInteraction, listenerOpts)
    }

    return cleanup
  }, [])

  useEffect(() => {
    let cancelled = false
    async function load() {
      try {
        const [contRes, fullyRes, samplesRes, tinyContRes, tinySamplesRes, fullyReplayRes] =
          await Promise.all([
            fetch('/data/continuous.json'),
            fetch('/data/fully.json'),
            fetch('/data/samples.json'),
            fetch('/data/tiny_continuous.json'),
            fetch('/data/tiny_samples.json'),
            fetch('/data/fully_replay.json'),
          ])
        if (
          !contRes.ok ||
          !fullyRes.ok ||
          !samplesRes.ok ||
          !tinyContRes.ok ||
          !tinySamplesRes.ok ||
          !fullyReplayRes.ok
        ) {
          throw new Error('Failed to load benchmark replay JSON bundles')
        }
        const [continuous, fully, samples, tinyContinuous, tinySamples, fullyReplay] =
          await Promise.all([
            contRes.json(),
            fullyRes.json(),
            samplesRes.json(),
            tinyContRes.json(),
            tinySamplesRes.json(),
            fullyReplayRes.json(),
          ])
        if (!cancelled) {
          setBundle({
            continuous,
            fully,
            samples,
            tinyContinuous,
            tinySamples,
            fullyReplay,
          })
        }
      } catch (err) {
        if (!cancelled) setError(err.message)
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="min-h-screen pb-10">
      <Header activeTab={activeTab} onTabChange={setActiveTab} />

      <main className="mx-auto mt-5 max-w-[1440px] px-4 sm:px-6">
        {activeTab === 'live' ? (
          <LiveView backendGate={backendGate} />
        ) : activeTab === 'verify' ? (
          <VerificationView
            continuousData={bundle?.continuous || null}
            backendGate={backendGate}
          />
        ) : (
          <>
            {error && (
              <div className="glass-card rounded-2xl border border-rose-500/40 p-6 text-sm text-rose-300">
                Error loading replay data: {error}
              </div>
            )}

            {!bundle && !error && (
              <div className="glass-card rounded-2xl p-10 text-center text-sm text-slate-300">
                Loading verified CIFAR-100-C & Tiny-ImageNet-C experiment logs and image packs...
              </div>
            )}

            {bundle && (
              <>
                {activeTab === 'continuous' ? (
                  <ContinuousView
                    datasets={{
                      cifar100: { data: bundle.continuous, samples: bundle.samples },
                      tiny_imagenet: { data: bundle.tinyContinuous, samples: bundle.tinySamples },
                    }}
                  />
                ) : (
                  <FullyView data={bundle.fully} replay={bundle.fullyReplay} />
                )}
              </>
            )}
          </>
        )}
      </main>
    </div>
  )
}
