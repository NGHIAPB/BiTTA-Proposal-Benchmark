import React, { useEffect, useState } from 'react'
import Header from './components/Header'
import ContinuousView from './components/ContinuousView'
import FullyView from './components/FullyView'
import LiveView from './components/LiveView'

export default function App() {
  const [activeTab, setActiveTab] = useState('continuous')
  const [bundle, setBundle] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false
    async function load() {
      try {
        const [contRes, fullyRes, samplesRes] = await Promise.all([
          fetch('/data/continuous.json'),
          fetch('/data/fully.json'),
          fetch('/data/samples.json'),
        ])
        if (!contRes.ok || !fullyRes.ok || !samplesRes.ok) {
          throw new Error('Failed to load benchmark replay JSON bundles')
        }
        const [continuous, fully, samples] = await Promise.all([
          contRes.json(),
          fullyRes.json(),
          samplesRes.json(),
        ])
        if (!cancelled) {
          setBundle({ continuous, fully, samples })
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
          <LiveView />
        ) : (
          <>
            {error && (
              <div className="glass-card rounded-2xl border border-rose-500/40 p-6 text-sm text-rose-300">
                Error loading replay data: {error}
              </div>
            )}

            {!bundle && !error && (
              <div className="glass-card rounded-2xl p-10 text-center text-sm text-slate-300">
                Loading verified CIFAR-100-C experiment logs and image packs...
              </div>
            )}

            {bundle && (
              <>
                {activeTab === 'continuous' ? (
                  <ContinuousView data={bundle.continuous} samples={bundle.samples} />
                ) : (
                  <FullyView data={bundle.fully} />
                )}
              </>
            )}
          </>
        )}
      </main>
    </div>
  )
}
