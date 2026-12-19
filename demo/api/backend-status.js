const BACKEND_GIST_FILE = 'live_backend.json'
const HEALTH_TIMEOUT_MS = 4500

function normalizeBaseUrl(raw) {
  return String(raw || '').trim().replace(/\/+$/, '')
}

export async function probeBackendStatus(gistIdOverride = '') {
  const gistId = String(
    gistIdOverride || process.env.GH_GIST_ID || process.env.VITE_BACKEND_GIST_ID || ''
  ).trim()
  const gistToken = String(process.env.GH_GIST_TOKEN || '').trim()

  if (!gistId) {
    return { configured: false, online: false, backend_url: '', health: null }
  }

  let backendUrl = ''
  try {
    const headers = {
      Accept: 'application/vnd.github+json',
      'User-Agent': 'BiTTA-Proposal-Demo',
    }
    if (gistToken) {
      headers.Authorization = `Bearer ${gistToken}`
    }

    const gistRes = await fetch(`https://api.github.com/gists/${encodeURIComponent(gistId)}`, {
      cache: 'no-store',
      headers,
    })
    if (!gistRes.ok) {
      return {
        configured: true,
        online: false,
        backend_url: '',
        health: null,
        reason: `gist_http_${gistRes.status}`,
      }
    }

    const gistData = await gistRes.json()
    const content = gistData?.files?.[BACKEND_GIST_FILE]?.content
    if (!content) {
      return {
        configured: true,
        online: false,
        backend_url: '',
        health: null,
        reason: 'missing_file',
      }
    }

    const parsed = JSON.parse(content)
    backendUrl = normalizeBaseUrl(parsed?.backend_url)
  } catch {
    return {
      configured: true,
      online: false,
      backend_url: '',
      health: null,
      reason: 'gist_error',
    }
  }

  if (!backendUrl) {
    return {
      configured: true,
      online: false,
      backend_url: '',
      health: null,
      reason: 'empty_url',
    }
  }

  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS)
  try {
    const healthRes = await fetch(`${backendUrl}/api/health`, {
      cache: 'no-store',
      signal: controller.signal,
    })
    if (!healthRes.ok) {
      return {
        configured: true,
        online: false,
        backend_url: backendUrl,
        health: null,
        reason: 'unreachable',
      }
    }
    const health = await healthRes.json()
    return {
      configured: true,
      online: true,
      backend_url: backendUrl,
      health,
    }
  } catch {
    return {
      configured: true,
      online: false,
      backend_url: backendUrl,
      health: null,
      reason: 'unreachable',
    }
  } finally {
    clearTimeout(timer)
  }
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store, max-age=0')
  const gistParam = typeof req.query?.gist === 'string' ? req.query.gist : ''
  const result = await probeBackendStatus(gistParam)
  return res.status(200).json(result)
}
