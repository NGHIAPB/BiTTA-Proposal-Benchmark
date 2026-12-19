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

  // Double-check backend status before sending email
  const status = await probeBackendStatus()
  if (status.online) {
    return res.status(200).json({ sent: false, skipped: 'backend_online' })
  }

  const body = typeof req.body === 'object' && req.body !== null ? req.body : {}
  const visitedUrl = String(body.url || 'https://tta-proposal.vercel.app/').slice(0, 300)
  const activeTab = String(body.activeTab || 'continuous').slice(0, 60)
  const userAgent = String(req.headers['user-agent'] || 'Unknown').slice(0, 300)
  const timeStr = formatVietnamTime(new Date(now))

  const subject = '[BiTTA Demo] Có người truy cập — Vui lòng bật Live GPU Backend'
  const text = [
    'Chào bạn,',
    '',
    'Có một người dùng vừa truy cập vào web demo BiTTA-Proposal trong khi Live GPU Backend đang tắt.',
    `Thời gian: ${timeStr} (Asia/Ho_Chi_Minh)`,
    `Trang truy cập: ${visitedUrl}`,
    `Tab hiện tại: ${activeTab}`,
    `Trình duyệt (UA): ${userAgent}`,
    '',
    'Vui lòng mở Google Colab và chạy Cell 1–3 trong file demo/colab/BiTTA_Live_GPU_Backend.ipynb để khởi động backend.',
    'Khi Cell 3 cập nhật URL lên GitHub Gist, màn hình chờ của người dùng sẽ tự động mở khoá trong vài giây.',
  ].join('\n')

  const html = `
    <div style="font-family: Arial, sans-serif; line-height: 1.6; color: #0f172a; max-width: 600px;">
      <h2 style="color: #059669; margin-bottom: 8px;">Thông báo truy cập Web Demo BiTTA-Proposal</h2>
      <p>Có người dùng vừa mở trang web demo khi <strong>Live GPU Backend đang ngoại tuyến</strong>.</p>
      <table style="border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px;">
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Thời gian</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(timeStr)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>URL</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(visitedUrl)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Tab hiện tại</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(activeTab)}</td></tr>
        <tr><td style="padding: 6px 10px; border: 1px solid #cbd5e1; background: #f8fafc;"><strong>Thiết bị / UA</strong></td><td style="padding: 6px 10px; border: 1px solid #cbd5e1;">${escapeHtml(userAgent)}</td></tr>
      </table>
      <p style="margin-top: 12px;">
        Vui lòng mở Google Colab và chạy <strong>Cell 1–3</strong> trong notebook
        <code>demo/colab/BiTTA_Live_GPU_Backend.ipynb</code>.
        Sau khi Cell 3 đồng bộ URL lên GitHub Gist, màn hình chờ của người dùng sẽ tự động mở khoá.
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
