import nodemailer from 'nodemailer'
import { probeBackendStatus } from './backend-status.js'

const COOLDOWN_MS = 180_000 // 3 minutes
let lastSentAt = 0

function formatVietnamTime(date) {
  try {
    return new Intl.DateTimeFormat('vi-VN', {
      timeZone: 'Asia/Ho_Chi_Minh',
      dateStyle: 'short',
      timeStyle: 'medium',
    }).format(date)
  } catch {
    return date.toISOString()
  }
}

function escapeHtml(raw) {
  return String(raw || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store, max-age=0')

  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' })
  }

  const gmailUser = String(process.env.GMAIL_USER || '').trim()
  const gmailPass = String(process.env.GMAIL_APP_PASSWORD || '').trim()
  const adminEmail = String(process.env.ADMIN_NOTIFY_EMAIL || gmailUser).trim()

  if (!gmailUser || !gmailPass) {
    return res.status(200).json({ sent: false, skipped: 'not_configured' })
  }

  const now = Date.now()
  if (lastSentAt > 0 && now - lastSentAt < COOLDOWN_MS) {
    const retryAfterS = Math.ceil((COOLDOWN_MS - (now - lastSentAt)) / 1000)
    return res.status(200).json({ sent: false, skipped: 'cooldown', retry_after_s: retryAfterS })
  }

  // Check live backend status to include in email (always notify on first user interaction)
  const status = await probeBackendStatus()
  const isBackendOnline = Boolean(status?.online)
  const backendStatusLabel = isBackendOnline
    ? `Online (${status.health?.gpu_name || status.health?.device || status.backend_url || 'ready'})`
    : 'Offline — cần chạy Cell 1–3'

  const body = typeof req.body === 'object' && req.body !== null ? req.body : {}
  const visitedUrl = String(body.url || 'https://tta-proposal.vercel.app/').slice(0, 300)
  const activeTab = String(body.activeTab || 'continuous').slice(0, 60)
  const interaction = String(body.interaction || 'interaction').slice(0, 40)
  const userAgent = String(req.headers['user-agent'] || 'Unknown').slice(0, 300)
  const timeStr = formatVietnamTime(new Date(now))

  const subject = isBackendOnline
    ? '[BiTTA Demo] Có người truy cập (Backend đang Online)'
    : '[BiTTA Demo] Có người truy cập — Vui lòng bật Live GPU Backend'
  const actionLine = isBackendOnline
    ? 'Live GPU Backend hiện đang hoạt động sẵn sàng.'
    : 'Vui lòng mở Google Colab và chạy Cell 1–3 trong file demo/colab/BiTTA_Live_GPU_Backend.ipynb để khởi động backend. Khi Cell 3 cập nhật URL lên GitHub Gist, màn hình chờ của người dùng sẽ tự động mở khoá trong vài giây.'
  const text = [
    'Chào bạn,',
    '',
    'Có một người dùng vừa truy cập và thao tác trên web demo BiTTA-Proposal.',
    `Trạng thái backend: ${backendStatusLabel}`,
    `Thời gian: ${timeStr} (Asia/Ho_Chi_Minh)`,
    `Tương tác đầu tiên: ${interaction}`,
    `Trang truy cập: ${visitedUrl}`,
    `Tab hiện tại: ${activeTab}`,
    `Trình duyệt (UA): ${userAgent}`,
    '',
    actionLine,
  ].join('\n')

  const statusColor = isBackendOnline ? '#059669' : '#d97706'
  const html = `
    <div style="font-family: Arial, sans-serif; line-height: 1.6; color: #0f172a; max-width: 600px;">
      <h2 style="color: ${statusColor}; margin-bottom: 8px;">Thông báo truy cập Web Demo BiTTA-Proposal</h2>
      <p>Có người dùng vừa truy cập và thực hiện tương tác đầu tiên trên web demo.</p>
      <table style="border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px;">
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Trạng thái Backend</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1; color: ${statusColor};"><strong>${escapeHtml(backendStatusLabel)}</strong></td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Thời gian</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(timeStr)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Tương tác đầu tiên</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(interaction)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>URL</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(visitedUrl)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Tab hiện tại</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(activeTab)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Thiết bị / UA</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(userAgent)}</td></tr>
      </table>
      <p style="margin-top: 12px;">
        ${
          isBackendOnline
            ? 'Live GPU Backend hiện đang hoạt động sẵn sàng.'
            : 'Vui lòng mở Google Colab và chạy <strong>Cell 1–3</strong> trong notebook <code>demo/colab/BiTTA_Live_GPU_Backend.ipynb</code>. Sau khi Cell 3 đồng bộ URL lên GitHub Gist, màn hình chờ của người dùng sẽ tự động mở khoá.'
        }
      </p>
    </div>
  `

  try {
    const transporter = nodemailer.createTransport({
      service: 'gmail',
      auth: {
        user: gmailUser,
        pass: gmailPass,
      },
    })

    await transporter.sendMail({
      from: `"BiTTA-Proposal Demo" <${gmailUser}>`,
      to: adminEmail,
      subject,
      text,
      html,
    })

    lastSentAt = now
    return res.status(200).json({ sent: true })
  } catch (err) {
    return res.status(500).json({
      sent: false,
      error: err?.message || 'Failed to send notification email',
    })
  }
}
