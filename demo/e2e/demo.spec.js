import { test, expect } from '@playwright/test'

test.describe('BiTTA-Proposal CIFAR-100-C Web Demo E2E', () => {
  test('1. Initial load & data bundle integrity (HTTP 200, zero console/page errors)', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []
    const badResponses = []

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    const dataStatuses = {}
    page.on('response', (res) => {
      const url = res.url()
      if (url.includes('/data/continuous.json')) dataStatuses.continuous = res.status()
      if (url.includes('/data/fully.json')) dataStatuses.fully = res.status()
      if (url.includes('/data/samples.json')) dataStatuses.samples = res.status()
      if (res.status() >= 400 && !url.includes('favicon.ico')) {
        badResponses.push(`${res.status()} ${url}`)
      }
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })

    await expect(page.getByRole('heading', { name: 'BiTTA-Proposal' })).toBeVisible()
    await expect(page.getByText('Test-Time Adaptation Benchmark', { exact: true })).toBeVisible()
    await expect(page.getByText('Verified Log Replay · Severity 5')).toBeVisible()

    expect(dataStatuses.continuous).toBe(200)
    expect(dataStatuses.fully).toBe(200)
    expect(dataStatuses.samples).toBe(200)
    expect(badResponses).toEqual([])
    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('2. Continuous Shift controls, KPIs, 6-method chart, playback & corruption jump', async ({
    page,
  }) => {
    await page.goto('/', { waitUntil: 'domcontentloaded' })

    await expect(page.getByText('64.16%')).toBeVisible()
    await expect(page.getByText('+1.45%').first()).toBeVisible()
    await expect(page.getByText('149,760 / 149,760 images processed')).toBeVisible()

    // 6 method trajectories rendered inside the Recharts line chart
    const lineCurves = page.locator('.recharts-line-curve')
    await expect(lineCurves).toHaveCount(6)

    // Reset to Frame 1/240 then Play & Pause
    await page.getByRole('button', { name: 'Reset' }).click()
    await expect(page.getByText('Domain 1/15 · Frame 1/240')).toBeVisible()

    await page.getByRole('button', { name: 'Play Stream' }).click()
    await page.waitForTimeout(700)
    await page.getByRole('button', { name: 'Pause Stream' }).click()
    await expect(page.getByText('Domain 1/15 · Frame 1/240')).not.toBeVisible()

    // Jump to Gaussian Noise & JPEG Compression pills
    await page.getByRole('button', { name: '1.Gauss' }).click()
    await expect(page.getByText('Domain 1/15 · Frame 16/240')).toBeVisible()

    await page.getByRole('button', { name: '15.JPEG' }).click()
    await expect(page.getByText('Domain 15/15 · Frame 240/240')).toBeVisible()

    // Switch metric mode and seed view
    await page.getByRole('button', { name: 'Per-Corruption Online (%)' }).click()
    await page.getByRole('button', { name: 'Seed 0' }).click()
    await page.getByRole('button', { name: 'Cumulative Mean (%)' }).click()
    await page.getByRole('button', { name: '3-Seed Mean' }).click()
  })

  test('3. Authentic CIFAR-100-C WebP images, prediction filters & inspection modal', async ({
    page,
  }) => {
    await page.goto('/', { waitUntil: 'domcontentloaded' })

    const sampleImgs = page.locator('img[src*="data/images/"]')
    await expect(sampleImgs.first()).toBeVisible()
    const imgCount = await sampleImgs.count()
    expect(imgCount).toBeGreaterThan(0)

    // Confirm every visible CIFAR-100-C image loaded properly
    for (let i = 0; i < imgCount; i++) {
      const ok = await sampleImgs.nth(i).evaluate((el) => el.complete && el.naturalWidth > 0)
      expect(ok).toBe(true)
    }

    // Exercise sample filters
    await page.getByRole('button', { name: 'TENT*/EATA* Collapse Cases' }).click()
    await expect(sampleImgs.first()).toBeVisible()
    await page.getByRole('button', { name: 'All Stream Samples' }).click()
    await expect(sampleImgs.first()).toBeVisible()
    await page.getByRole('button', { name: 'Proposal Wins vs Original BiTTA' }).click()
    await expect(sampleImgs.first()).toBeVisible()

    // Open inspection modal from the first sample card
    await sampleImgs.first().locator('xpath=ancestor::button').click()
    await expect(page.getByText('Ground Truth Label')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Close sample modal' })).toBeVisible()
    await page.getByRole('button', { name: 'Close sample modal' }).click()
    await expect(page.getByText('Ground Truth Label')).not.toBeVisible()
  })

  test('4. Fully TTA (7 Methods including MEMO) KPIs, chart & 15x7 table', async ({
    page,
  }) => {
    await page.goto('/', { waitUntil: 'domcontentloaded' })

    await page.getByRole('button', { name: 'Fully TTA (7 Methods)' }).click()

    await expect(page.getByText('59.96%')).toBeVisible()
    await expect(page.getByText('+0.38%')).toBeVisible()
    await expect(page.getByText('58.92% / 57.57% / 53.78%')).toBeVisible()
    await expect(page.getByText('34.18%')).toBeVisible()
    await expect(page.getByText('23.80%')).toBeVisible()

    // BarChart rendered
    await expect(page.locator('.recharts-bar-rectangle').first()).toBeVisible()

    // Table has 15 rows by default
    const rows = page.locator('tbody tr')
    await expect(rows).toHaveCount(15)
    await expect(page.getByText('Mean ± Std (3 Seeds)')).toBeVisible()

    // Filter by Noise (3 corruptions) then reset to All (15)
    await page.getByRole('button', { name: 'Noise', exact: true }).click()
    await expect(rows).toHaveCount(3)
    await page.getByRole('button', { name: 'All', exact: true }).click()
    await expect(rows).toHaveCount(15)
  })

  test('5. Responsive layout has no horizontal page overflow on desktop and mobile', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 })
    await page.goto('/', { waitUntil: 'domcontentloaded' })
    const desktopOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1
    )
    expect(desktopOverflow).toBe(false)

    await page.setViewportSize({ width: 375, height: 812 })
    await page.waitForTimeout(200)
    const mobileOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1
    )
    expect(mobileOverflow).toBe(false)
  })

  test('6. Live GPU Stream tab connects, checks health, and renders SSE stream', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    const TINY_WEBP =
      'data:image/webp;base64,UklGRjAAAABXRUJQVlA4ICQAAABQAQCdASoCAAIAAUAmJaAABOOAAPDP//d5v/+3m//7eb/fkAA='

    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        headers: { 'Access-Control-Allow-Origin': '*' },
        body: JSON.stringify({
          status: 'ok',
          device: 'cuda:0 (Tesla T4)',
          cuda_available: true,
          gpu_name: 'Tesla T4',
          weights_available: { '0': true, '1': true, '2': true },
          supported_corruptions: ['gaussian_noise', 'shot_noise', 'defocus_blur', 'snow'],
          supported_methods: ['bitta_proposal', 'bitta_baseline'],
        }),
      })
    })

    const makeSamples = (correctFlags) =>
      correctFlags.map((ok, i) => ({
        img_b64: TINY_WEBP,
        gt_idx: i,
        gt_name: ['beaver', 'dolphin', 'otter'][i],
        pred_idx: ok ? i : i + 10,
        pred_name: ok ? ['beaver', 'dolphin', 'otter'][i] : ['rose', 'tulip', 'oak'][i],
        is_correct: ok,
      }))

    const sseBody = [
      `event: meta\ndata: ${JSON.stringify({
        device: 'cuda:0 (Tesla T4)',
        cuda_available: true,
        gpu_name: 'Tesla T4',
        dataset: 'CIFAR-100-C (Severity 5)',
        seed: 0,
        reset_per_corruption: false,
        setting: 'Continuous Shift',
        corruptions: ['gaussian_noise', 'shot_noise'],
        methods: ['bitta_proposal', 'bitta_baseline'],
        samples_per_corruption: 128,
        batches_per_corruption: 2,
        total_batches: 4,
        total_images: 256,
        batch_size: 64,
      })}`,
      `event: batch\ndata: ${JSON.stringify({
        batch_idx: 0,
        local_batch_idx: 0,
        total_batches: 4,
        corruption: 'gaussian_noise',
        corruption_idx: 0,
        images_processed: 64,
        total_images: 256,
        batch_time_ms: 420.5,
        elapsed_s: 0.42,
        metrics: {
          bitta_proposal: {
            cum_acc: 62.5,
            batch_acc: 62.5,
            num_correct_mem: 2,
            num_wrong_mem: 1,
            platt_a: 1.0,
            platt_b: 0.0,
            platt_fitted: false,
            platt_n_pairs: 3,
            sel_mean_conf: 0.31,
          },
          bitta_baseline: {
            cum_acc: 60.94,
            batch_acc: 60.94,
            num_correct_mem: 1,
            num_wrong_mem: 2,
            platt_a: null,
            platt_b: null,
            platt_fitted: null,
            platt_n_pairs: null,
            sel_mean_conf: null,
          },
        },
        queried_samples: {
          bitta_proposal: makeSamples([true, false, true]),
          bitta_baseline: makeSamples([false, false, true]),
        },
      })}`,
      `event: batch\ndata: ${JSON.stringify({
        batch_idx: 1,
        local_batch_idx: 1,
        total_batches: 4,
        corruption: 'shot_noise',
        corruption_idx: 1,
        images_processed: 128,
        total_images: 256,
        batch_time_ms: 390.0,
        elapsed_s: 0.85,
        metrics: {
          bitta_proposal: {
            cum_acc: 68.75,
            batch_acc: 75.0,
            num_correct_mem: 4,
            num_wrong_mem: 2,
            platt_a: 1.425,
            platt_b: -0.312,
            platt_fitted: true,
            platt_n_pairs: 24,
            sel_mean_conf: 0.482,
          },
          bitta_baseline: {
            cum_acc: 64.06,
            batch_acc: 67.19,
            num_correct_mem: 2,
            num_wrong_mem: 4,
            platt_a: null,
            platt_b: null,
            platt_fitted: null,
            platt_n_pairs: null,
            sel_mean_conf: null,
          },
        },
        queried_samples: {
          bitta_proposal: makeSamples([true, true, false]),
          bitta_baseline: makeSamples([false, true, false]),
        },
      })}`,
      `event: done\ndata: ${JSON.stringify({
        total_batches: 2,
        total_images: 128,
        elapsed_s: 1.2,
        final_cum_acc: { bitta_proposal: 68.75, bitta_baseline: 64.06 },
      })}`,
      '',
    ].join('\n\n')

    await page.route('**/api/live/stream*', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream; charset=utf-8',
        headers: {
          'Access-Control-Allow-Origin': '*',
          'Cache-Control': 'no-cache',
        },
        body: sseBody,
      })
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()

    await expect(page.getByText('Real-Time GPU Backend Connection (FastAPI + SSE)')).toBeVisible()
    await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')
    await page.getByRole('button', { name: 'Check Health' }).click()
    await expect(page.getByText('Tesla T4', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: 'Fast 512 imgs' }).click()
    await page.getByRole('button', { name: 'Start Live Run' }).click()

    await expect(page.getByText('68.75%').first()).toBeVisible()
    await expect(page.getByText('64.06%').first()).toBeVisible()
    await expect(page.getByText('+4.69%').first()).toBeVisible()
    await expect(page.getByText('a=1.425 · b=-0.312')).toBeVisible()
    await expect(page.getByText('Active', { exact: true })).toBeVisible()
    await expect(page.getByText('Completed in 1.2s')).toBeVisible()

    await expect(page.locator('.recharts-line-curve')).toHaveCount(2)
    const liveImgs = page.locator('img[src^="data:image/webp;base64,"]')
    await expect(liveImgs).toHaveCount(6)

    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('7. Tiny-ImageNet-C Continuous Replay switches cleanly and loads WebP samples', async ({
    page,
  }) => {
    await page.goto('/', { waitUntil: 'domcontentloaded' })

    await page.getByRole('button', { name: 'Tiny-ImageNet-C (200 classes)' }).click()

    await expect(page.getByText('42.11%', { exact: true })).toBeVisible()
    await expect(page.getByText('+1.23%', { exact: true }).first()).toBeVisible()
    await expect(page.locator('.recharts-line-curve')).toHaveCount(6)

    const tinyImgs = page.locator('img[src*="data/images_tiny/"]')
    await expect(tinyImgs.first()).toBeVisible()
    const count = await tinyImgs.count()
    expect(count).toBeGreaterThan(0)
    for (let i = 0; i < count; i++) {
      const ok = await tinyImgs.nth(i).evaluate((el) => el.complete && el.naturalWidth > 0)
      expect(ok).toBe(true)
    }
  })

  test('8. Fully TTA Per-Corruption Online Replay Stream plays and renders samples', async ({
    page,
  }) => {
    await page.goto('/', { waitUntil: 'domcontentloaded' })

    await page.getByRole('button', { name: 'Fully TTA (7 Methods)' }).click()
    await expect(
      page.getByText('Per-Corruption Online Replay Stream (CIFAR-100-C Fully TTA)')
    ).toBeVisible()

    await page.getByRole('button', { name: '8.Snow' }).click()
    await page.getByRole('button', { name: 'Reset Domain' }).click()
    await expect(page.getByText(/Batch 1\/156/)).toBeVisible()

    await page.getByRole('button', { name: 'Play Domain' }).click()
    await page.waitForTimeout(400)
    await page.getByRole('button', { name: 'Pause Domain' }).click()

    await expect(page.locator('.recharts-line-curve')).toHaveCount(6)
    const sampleImgs = page.locator('img[src*="data/images/"]')
    await expect(sampleImgs.first()).toBeVisible()
    const ok = await sampleImgs.first().evaluate((el) => el.complete && el.naturalWidth > 0)
    expect(ok).toBe(true)
  })

  test('9. Live GPU Stream supports ImageNet-C (1,000 cls) dataset selection and SSE request', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    const TINY_WEBP =
      'data:image/webp;base64,UklGRjAAAABXRUJQVlA4ICQAAABQAQCdASoCAAIAAUAmJaAABOOAAPDP//d5v/+3m//7eb/fkAA='

    let capturedStreamUrl = ''
    await page.route('**/api/live/stream*', async (route) => {
      capturedStreamUrl = route.request().url()
      const sseBody = [
        `event: meta\ndata: ${JSON.stringify({
          device: 'cuda:0 (Tesla T4)',
          cuda_available: true,
          gpu_name: 'Tesla T4',
          dataset: 'imagenet_c',
          dataset_name: 'ImageNet-C (Severity 5)',
          num_classes: 1000,
          img_size: 224,
          seed: 0,
          reset_per_corruption: false,
          setting: 'Continuous Shift',
          corruptions: ['gaussian_noise'],
          methods: ['bitta_proposal', 'bitta_baseline'],
          samples_per_corruption: 256,
          batches_per_corruption: 4,
          total_batches: 4,
          total_images: 256,
          batch_size: 64,
        })}`,
        `event: batch\ndata: ${JSON.stringify({
          batch_idx: 0,
          local_batch_idx: 0,
          total_batches: 4,
          corruption: 'gaussian_noise',
          corruption_idx: 0,
          images_processed: 64,
          total_images: 256,
          batch_time_ms: 510.0,
          elapsed_s: 0.51,
          metrics: {
            bitta_proposal: {
              cum_acc: 31.25,
              batch_acc: 31.25,
              num_correct_mem: 1,
              num_wrong_mem: 2,
              platt_a: 1.0,
              platt_b: 0.0,
              platt_fitted: false,
              platt_n_pairs: 3,
              sel_mean_conf: 0.19,
            },
            bitta_baseline: {
              cum_acc: 28.13,
              batch_acc: 28.13,
              num_correct_mem: 1,
              num_wrong_mem: 2,
              platt_a: null,
              platt_b: null,
              platt_fitted: null,
              platt_n_pairs: null,
              sel_mean_conf: null,
            },
          },
          queried_samples: {
            bitta_proposal: [
              { img_b64: TINY_WEBP, gt_idx: 1, gt_name: 'goldfish', pred_idx: 1, pred_name: 'goldfish', is_correct: true },
              { img_b64: TINY_WEBP, gt_idx: 291, gt_name: 'lion', pred_idx: 292, pred_name: 'tiger', is_correct: false },
              { img_b64: TINY_WEBP, gt_idx: 817, gt_name: 'sports car', pred_idx: 817, pred_name: 'sports car', is_correct: true },
            ],
            bitta_baseline: [
              { img_b64: TINY_WEBP, gt_idx: 1, gt_name: 'goldfish', pred_idx: 2, pred_name: 'great white shark', is_correct: false },
              { img_b64: TINY_WEBP, gt_idx: 291, gt_name: 'lion', pred_idx: 291, pred_name: 'lion', is_correct: true },
              { img_b64: TINY_WEBP, gt_idx: 817, gt_name: 'sports car', pred_idx: 751, pred_name: 'racer', is_correct: false },
            ],
          },
        })}`,
        `event: done\ndata: ${JSON.stringify({
          total_batches: 1,
          total_images: 64,
          elapsed_s: 0.6,
          final_cum_acc: { bitta_proposal: 31.25, bitta_baseline: 28.13 },
        })}`,
        '',
      ].join('\n\n')

      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream; charset=utf-8',
        headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache' },
        body: sseBody,
      })
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()
    await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')

    await page.getByRole('button', { name: 'ImageNet-C (1,000 cls)' }).click()
    await expect(page.getByText('No checkpoint needed')).toBeVisible()
    await expect(page.getByLabel('Samples / Corruption')).toHaveValue('256')

    await page.getByRole('button', { name: 'Start Live Run' }).click()

    await expect(page.getByText('31.25%', { exact: true }).first()).toBeVisible()
    expect(capturedStreamUrl).toContain('dataset=imagenet_c')
    await expect(page.getByText('28.13%', { exact: true }).first()).toBeVisible()
    await expect(page.getByText('+3.12%').first()).toBeVisible()
    await expect(page.getByText('sports car').first()).toBeVisible()

    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('10. Live GPU Stream renders 5 Application datasets (no GTSRB), Continuous Only & PlantDoc', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    let capturedStreamUrl = ''
    await page.route('**/api/live/stream*', async (route) => {
      capturedStreamUrl = route.request().url()
      const sseBody = [
        `event: meta\ndata: ${JSON.stringify({
          device: 'cuda:0 (Tesla T4)',
          cuda_available: true,
          gpu_name: 'Tesla T4',
          dataset: 'plantdoc',
          dataset_name: 'PlantVillage → PlantDoc (Natural Field Shift)',
          num_classes: 28,
          img_size: 224,
          seed: 0,
          reset_per_corruption: false,
          setting: 'Continuous Shift',
          corruptions: ['field_natural'],
          methods: ['bitta_proposal', 'bitta_baseline'],
          samples_per_corruption: 512,
          batches_per_corruption: 8,
          total_batches: 8,
          total_images: 512,
          batch_size: 64,
        })}`,
        `event: done\ndata: ${JSON.stringify({
          total_batches: 0,
          total_images: 0,
          elapsed_s: 0.1,
          final_cum_acc: { bitta_proposal: 0.0, bitta_baseline: 0.0 },
        })}`,
        '',
      ].join('\n\n')
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream; charset=utf-8',
        headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache' },
        body: sseBody,
      })
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()

    await expect(page.getByRole('button', { name: 'Food-101 (101 cls)' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'GTSRB Signs (43 cls)' })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'RESISC45 Satellite (45 cls)' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'PlantVillage → PlantDoc (28 cls)' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'PathMNIST Medical (9 cls)' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Stanford Cars (196 cls)' })).toBeVisible()

    await page.getByRole('button', { name: 'PlantVillage → PlantDoc (28 cls)' }).click()
    await expect(
      page.getByText('Natural Domain Shift: PlantVillage (Lab) → PlantDoc (Field, 28 matched classes)')
    ).toBeVisible()
    await expect(page.getByRole('button', { name: 'Fully TTA', exact: true })).toBeDisabled()

    await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')
    await page.getByRole('button', { name: 'Start Live Run' }).click()

    await expect(page.getByText('Completed in 0.1s')).toBeVisible()
    expect(capturedStreamUrl).toContain('dataset=plantdoc')
    expect(capturedStreamUrl).toContain('corruptions=field_natural')
    expect(capturedStreamUrl).toContain('reset_per_corruption=false')

    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('11. Live GPU Stream auto-detects backend URL via Magic Link and GitHub Gist API', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    await page.route('https://api.github.com/gists/demo-gist-id', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        headers: { 'Access-Control-Allow-Origin': '*' },
        body: JSON.stringify({
          files: {
            'live_backend.json': {
              content: JSON.stringify({
                backend_url: 'https://auto-demo.trycloudflare.com',
                gpu: 'NVIDIA L4',
              }),
            },
          },
        }),
      })
    })

    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        headers: { 'Access-Control-Allow-Origin': '*' },
        body: JSON.stringify({
          status: 'ok',
          device: 'cuda:0 (NVIDIA L4)',
          cuda_available: true,
          gpu_name: 'NVIDIA L4',
          weights_available: { '0': true, '1': true, '2': true },
          supported_corruptions: ['gaussian_noise'],
          supported_methods: ['bitta_proposal', 'bitta_baseline'],
        }),
      })
    })

    // 1) Magic Link (?tab=live&backend=...)
    await page.goto('/?tab=live&backend=http://127.0.0.1:8000', { waitUntil: 'networkidle' })
    await expect(page.getByText('Real-Time GPU Backend Connection (FastAPI + SSE)')).toBeVisible()
    await expect(page.getByLabel('Backend URL')).toHaveValue('http://127.0.0.1:8000')
    await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()
    expect(page.url()).not.toContain('backend=')

    // 2) GitHub Gist Auto-Detect (?tab=live&gist=demo-gist-id)
    await page.goto('/?tab=live&gist=demo-gist-id', { waitUntil: 'networkidle' })
    await expect(page.getByLabel('Backend URL')).toHaveValue('https://auto-demo.trycloudflare.com')
    await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()
    expect(page.url()).not.toContain('gist=')

    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('12. Live Log Terminal Drawer and Multi-Run Summary Export work end-to-end', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    const samplePng =
      'data:image/webp;base64,UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA='
    const makeSamples = (flags) =>
      flags.map((ok, i) => ({
        img_b64: samplePng,
        gt_idx: i,
        gt_name: `class_${i}`,
        pred_idx: ok ? i : i + 1,
        pred_name: ok ? `class_${i}` : `wrong_${i}`,
        is_correct: ok,
      }))

    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        headers: { 'Access-Control-Allow-Origin': '*' },
        body: JSON.stringify({
          status: 'ok',
          device: 'cuda:0 (NVIDIA L4)',
          cuda_available: true,
          gpu_name: 'NVIDIA L4',
          weights_available: { '0': true, '1': true, '2': true },
          supported_corruptions: ['gaussian_noise', 'snow'],
          supported_methods: ['bitta_proposal', 'bitta_baseline'],
        }),
      })
    })

    const sseBody = [
      `event: log\ndata: ${JSON.stringify({
        ts: '2026-12-19T08:00:00Z',
        level: 'info',
        phase: 'init',
        message: 'Initializing live run: dataset=CIFAR-100-C | seed=0',
      })}`,
      `event: log\ndata: ${JSON.stringify({
        ts: '2026-12-19T08:00:01Z',
        level: 'load',
        phase: 'model',
        message: 'Loading model for bitta_proposal (cp_last_0.pth.tar)...',
      })}`,
      `event: meta\ndata: ${JSON.stringify({
        device: 'cuda:0 (NVIDIA L4)',
        cuda_available: true,
        gpu_name: 'NVIDIA L4',
        dataset: 'cifar100',
        dataset_name: 'CIFAR-100-C (Severity 5)',
        seed: 0,
        reset_per_corruption: false,
        setting: 'Continuous Shift',
        corruptions: ['gaussian_noise', 'snow'],
        methods: ['bitta_proposal', 'bitta_baseline'],
        samples_per_corruption: 64,
        batches_per_corruption: 1,
        total_batches: 2,
        total_images: 128,
        batch_size: 64,
      })}`,
      `event: log\ndata: ${JSON.stringify({
        ts: '2026-12-19T08:00:02Z',
        level: 'load',
        phase: 'data',
        message: 'Loading domain 1/2: gaussian_noise (64 samples)...',
      })}`,
      `event: batch\ndata: ${JSON.stringify({
        batch_idx: 0,
        local_batch_idx: 0,
        total_batches: 2,
        corruption: 'gaussian_noise',
        corruption_idx: 0,
        images_processed: 64,
        total_images: 128,
        batch_time_ms: 210.0,
        elapsed_s: 0.25,
        metrics: {
          bitta_proposal: {
            cum_acc: 64.06,
            batch_acc: 64.06,
            num_correct_mem: 2,
            num_wrong_mem: 1,
            platt_a: 1.0,
            platt_b: 0.0,
            platt_fitted: false,
            platt_n_pairs: 3,
            sel_mean_conf: 0.32,
          },
          bitta_baseline: {
            cum_acc: 60.94,
            batch_acc: 60.94,
            num_correct_mem: 1,
            num_wrong_mem: 2,
            platt_a: null,
            platt_b: null,
            platt_fitted: null,
            platt_n_pairs: null,
            sel_mean_conf: null,
          },
        },
        queried_samples: {
          bitta_proposal: makeSamples([true, false, true]),
          bitta_baseline: makeSamples([false, false, true]),
        },
      })}`,
      `event: batch\ndata: ${JSON.stringify({
        batch_idx: 1,
        local_batch_idx: 0,
        total_batches: 2,
        corruption: 'snow',
        corruption_idx: 1,
        images_processed: 128,
        total_images: 128,
        batch_time_ms: 195.0,
        elapsed_s: 0.5,
        metrics: {
          bitta_proposal: {
            cum_acc: 70.31,
            batch_acc: 76.56,
            num_correct_mem: 4,
            num_wrong_mem: 2,
            platt_a: 1.35,
            platt_b: -0.22,
            platt_fitted: true,
            platt_n_pairs: 21,
            sel_mean_conf: 0.49,
          },
          bitta_baseline: {
            cum_acc: 65.63,
            batch_acc: 70.31,
            num_correct_mem: 2,
            num_wrong_mem: 4,
            platt_a: null,
            platt_b: null,
            platt_fitted: null,
            platt_n_pairs: null,
            sel_mean_conf: null,
          },
        },
        queried_samples: {
          bitta_proposal: makeSamples([true, true, false]),
          bitta_baseline: makeSamples([false, true, false]),
        },
      })}`,
      `event: log\ndata: ${JSON.stringify({
        ts: '2026-12-19T08:00:03Z',
        level: 'ok',
        phase: 'done',
        message: 'Run completed in 0.50s (128 imgs) | Proposal=70.31% | Orig=65.63%',
      })}`,
      `event: done\ndata: ${JSON.stringify({
        total_batches: 2,
        total_images: 128,
        elapsed_s: 0.5,
        final_cum_acc: { bitta_proposal: 70.31, bitta_baseline: 65.63 },
      })}`,
      '',
    ].join('\n\n')

    await page.route('**/api/live/stream*', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream; charset=utf-8',
        headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache' },
        body: sseBody,
      })
    })

    await page.route('**/api/notify-admin', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ sent: false, skipped: 'test_mock' }),
      })
    })

    await page.goto('/?tab=live&backend=http://127.0.0.1:8000', { waitUntil: 'networkidle' })
    await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()

    // Trigger live run
    await page.getByRole('button', { name: 'Start Live Run' }).click()
    await expect(page.getByText('Completed in 0.5s')).toBeVisible()

    // Open docked bottom terminal drawer and inspect backend + client logs
    await page.getByTestId('live-log-toggle').click()
    const drawer = page.getByTestId('live-terminal-drawer')
    await expect(drawer).toBeVisible()
    await expect(drawer.getByText(/Initializing live run: dataset=CIFAR-100-C/)).toBeVisible()
    await expect(drawer.getByText(/Loading model for bitta_proposal/)).toBeVisible()
    await expect(drawer.getByText(/Run completed in 0.50s/)).toBeVisible()
    await expect(drawer.getByText(/Connected: NVIDIA L4/)).toBeVisible()

    // Copy, Clear, and Close controls work cleanly
    await drawer.getByRole('button', { name: 'Copy' }).click()
    await drawer.getByRole('button', { name: 'Clear' }).click()
    await expect(drawer.getByText(/No pipeline logs yet/)).toBeVisible()
    await drawer.getByRole('button', { name: 'Close terminal' }).click()
    await expect(drawer).toBeHidden()

    // Multi-Run Overview & Per-Domain Breakdown + Export buttons
    const summary = page.getByTestId('live-results-summary')
    await expect(summary).toBeVisible()
    await expect(summary.getByText('CIFAR-100-C (Severity 5)').first()).toBeVisible()
    await expect(summary.getByText('Gaussian Noise')).toBeVisible()
    await expect(summary.getByText('Snow')).toBeVisible()
    await expect(summary.getByRole('button', { name: 'Export Run CSV' })).toBeVisible()
    await expect(summary.getByRole('button', { name: 'Export Run JSON' })).toBeVisible()

    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('13. Backend readiness gate notifies admin on offline arrival and auto-unlocks Live tab', async ({
    browser,
  }) => {
    const context = await browser.newContext()
    const page = await context.newPage()
    const consoleErrors = []
    const pageErrors = []
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    let backendOnline = false
    let notifyCount = 0

    await page.addInitScript(() => {
      window.__BITTA_POLL_MS__ = 300
    })

    await page.route('**/api/backend-status*', async (route) => {
      if (backendOnline) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            configured: true,
            online: true,
            backend_url: 'https://live-ready.trycloudflare.com',
            health: {
              status: 'ok',
              device: 'cuda:0 (NVIDIA L4)',
              cuda_available: true,
              gpu_name: 'NVIDIA L4',
              weights_available: { '0': true, '1': true, '2': true },
              supported_corruptions: ['gaussian_noise'],
              supported_methods: ['bitta_proposal', 'bitta_baseline'],
            },
          }),
        })
      } else {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            configured: true,
            online: false,
            backend_url: '',
            health: null,
          }),
        })
      }
    })

    await page.route('**/api/notify-admin', async (route) => {
      notifyCount += 1
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ sent: true }),
      })
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })

    // No email notification before any user interaction
    await page.waitForTimeout(350)
    expect(notifyCount).toBe(0)

    // User can still use Continuous Shift and Fully TTA while backend is offline;
    // first interaction anywhere triggers admin notification once.
    await expect(page.getByText('64.16%')).toBeVisible()
    await page.getByRole('button', { name: /Fully TTA \(7 Methods\)/i }).click()
    await expect(page.getByText('59.96%').first()).toBeVisible()
    await expect.poll(() => notifyCount).toBe(1)

    // Live GPU Stream shows waiting lock screen and hides controls (no duplicate email)
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()
    await expect(page.getByTestId('live-backend-waiting')).toBeVisible()
    await expect(page.getByText('Vui lòng đợi backend khởi động')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start Live Run' })).toHaveCount(0)
    expect(notifyCount).toBe(1)

    // Flip backend online -> waiting screen disappears automatically
    backendOnline = true
    await expect(page.getByTestId('live-backend-waiting')).toBeHidden({ timeout: 5000 })
    await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start Live Run' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Start Live Run' })).toBeEnabled()
    expect(notifyCount).toBe(1)
    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
    await context.close()

    // Verify ?admin=1 suppresses admin email notification even after user interaction
    const adminCtx = await browser.newContext()
    const adminPage = await adminCtx.newPage()
    let adminNotifyCount = 0
    await adminPage.route('**/api/backend-status*', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          configured: true,
          online: false,
          backend_url: '',
          health: null,
        }),
      })
    })
    await adminPage.route('**/api/notify-admin', async (route) => {
      adminNotifyCount += 1
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ sent: true }),
      })
    })
    await adminPage.goto('/?admin=1', { waitUntil: 'domcontentloaded' })
    await adminPage.getByRole('button', { name: /Fully TTA \(7 Methods\)/i }).click()
    await adminPage.waitForTimeout(400)
    expect(adminNotifyCount).toBe(0)
    await adminCtx.close()
  })

  test('14. Live GPU Stream dataset hover tooltip displays Vietnamese details above buttons', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()

    const tooltip = page.getByTestId('dataset-hover-tooltip')
    await expect(tooltip).toBeHidden()

    const cifarBtn = page.getByRole('button', { name: 'CIFAR-100-C (100 cls)' })
    await cifarBtn.hover()
    await expect(tooltip).toBeVisible()
    await expect(tooltip).toContainText('Chuẩn benchmark')
    await expect(tooltip).toContainText('100 lớp')
    await expect(tooltip).toContainText('32×32 px')

    const tooltipBox = await tooltip.boundingBox()
    const buttonBox = await cifarBtn.boundingBox()
    expect(tooltipBox).not.toBeNull()
    expect(buttonBox).not.toBeNull()
    expect(tooltipBox.y + tooltipBox.height).toBeLessThanOrEqual(buttonBox.y + 4)

    const pathBtn = page.getByRole('button', { name: 'PathMNIST Medical (9 cls)' })
    await pathBtn.hover()
    await expect(tooltip).toBeVisible()
    await expect(tooltip).toContainText('Ứng dụng · Y tế')
    await expect(tooltip).toContainText('9 lớp mô bệnh học')

    await page.getByText('Live Stream Configuration').hover()
    await expect(tooltip).toBeHidden()

    expect(consoleErrors).toEqual([])
    expect(pageErrors).toEqual([])
  })

  test('15. Verification tab verifies sample selection, Pre-BN order, and CIFAR-100-C Continuous reproduction', async ({
    page,
  }) => {
    const consoleErrors = []
    const pageErrors = []

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    })
    page.on('pageerror', (err) => {
      pageErrors.push(err.message)
    })

    const TINY_WEBP =
      'data:image/webp;base64,UklGRjAAAABXRUJQVlA4ICQAAABQAQCdASoCAAIAAUAmJaAABOOAAPDP//d5v/+3m//7eb/fkAA='

    const makeSelectionPayload = ({ corruption, offset, seed, preIdx, postIdx }) => {
      const preSamples = Array.from({ length: 64 }, (_, i) => ({
        idx: i,
        conf: Number((0.03 + (i / 63) * 0.94).toFixed(4)),
        rank_lowest_conf: i + 1,
        selected: preIdx.includes(i),
      }))
      const postSamples = Array.from({ length: 64 }, (_, i) => {
        const conf = Number((0.03 + (i / 63) * 0.94).toFixed(4))
        const pHat = conf
        const dist05 = Math.abs(pHat - 0.5)
        const hb = -(pHat * Math.log(pHat) + (1 - pHat) * Math.log(1 - pHat))
        return {
          idx: i,
          conf,
          p_hat: pHat,
          dist_05: Number(dist05.toFixed(4)),
          h_b: Number(hb.toFixed(4)),
          rank_closest_05: 0,
          selected: postIdx.includes(i),
          selected_pre: preIdx.includes(i),
        }
      })
      const makeThumbs = (indices, isPost) =>
        indices.map((idx, pos) => ({
          idx,
          img_b64: TINY_WEBP,
          gt_idx: idx,
          gt_name: pos === 0 ? 'apple' : pos === 1 ? 'bear' : 'bus',
          pred_idx: pos === 0 ? idx : idx + 1,
          pred_name: pos === 0 ? 'apple' : pos === 1 ? 'lion' : 'truck',
          is_correct: pos === 0,
          conf: Number((0.12 + pos * 0.08).toFixed(4)),
          p_hat: isPost ? 0.501 : null,
          dist_05: isPost ? 0.001 : null,
          h_b: isPost ? 0.6931 : null,
        }))

      return {
        passed: true,
        mode: 'live_backend',
        dataset: 'cifar100',
        corruption,
        offset,
        seed,
        weights_loaded: true,
        batches_run: 8,
        images_processed: 512,
        batch_size: 64,
        k: 3,
        platt_params: { a: 2.0, b: -0.8, n_pairs_at_fit: 21, fallback: false },
        pre_calibration: {
          batch_idx: 1,
          passed: true,
          rule: 'mc_conf (argmin C(x))',
          selected_indices: preIdx,
          expected_indices: preIdx,
          samples: preSamples,
          selected_thumbs: makeThumbs(preIdx, false),
        },
        post_calibration: {
          batch_idx: 8,
          passed: true,
          rule: 'info_max (argmax h_b(p_hat) = argmin |p_hat - 0.5|)',
          selected_indices: postIdx,
          expected_indices: postIdx,
          overlap_with_pre: 0,
          samples: postSamples,
          selected_thumbs: makeThumbs(postIdx, true),
        },
        checked_at: '2026-12-22T07:30:00Z',
      }
    }

    const mockBackendUrl = 'https://mock-verify.trycloudflare.com'
    let selCallCount = 0
    await page.route(`${mockBackendUrl}/api/health`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'ok', device: 'cuda', gpu_name: 'NVIDIA L4' }),
      })
    })
    await page.route(`${mockBackendUrl}/api/verify/selection*`, async (route) => {
      selCallCount += 1
      const payload =
        selCallCount === 1
          ? makeSelectionPayload({
              corruption: 'gaussian_noise',
              offset: 128,
              seed: 101010,
              preIdx: [0, 1, 2],
              postIdx: [30, 31, 32],
            })
          : makeSelectionPayload({
              corruption: 'snow',
              offset: 2048,
              seed: 202020,
              preIdx: [4, 5, 6],
              postIdx: [40, 41, 42],
            })
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(payload),
      })
    })
    await page.route(`${mockBackendUrl}/api/verify/pre-bn*`, async (route) => {
      const order = [
        'evaluation_online',
        'pre_active_sample_selection',
        'active_sample_selection',
        'test_time_adaptation',
      ]
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          passed: true,
          mode: 'live_backend',
          dataset: 'cifar100',
          corruption: 'fog',
          offset: 512,
          seed: 303030,
          weights_loaded: true,
          n_batches: 3,
          images_processed: 192,
          batch_size: 64,
          bn_layers_checked: 20,
          call_order: order,
          expected_order: order,
          order_ok: true,
          bn_delta_at_eval: 0.0,
          bn_delta_after_pre_select: 42.125,
          eval_before_bn_update: true,
          bn_updated_after_eval: true,
          batches: [1, 2, 3].map((b) => ({
            batch_idx: b,
            call_order: order,
            order_ok: true,
            bn_delta_at_eval: 0.0,
            bn_delta_after_pre_select: 40 + b,
            eval_before_bn_update: true,
            bn_updated_after_eval: true,
            passed: true,
          })),
          checked_at: '2026-12-22T07:30:00Z',
        }),
      })
    })
    let pollCount = 0
    const mockJobId = 'repro_20261224_091500_abc123'
    await page.route(`${mockBackendUrl}/api/jobs/repro/latest`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ job: null }),
      })
    })
    await page.route(`${mockBackendUrl}/api/jobs/repro?*`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          job_id: mockJobId,
          status: 'running',
          dataset: 'cifar100',
          setting: 'Continuous Shift',
          seeds: [0],
          samples_per_corruption: 512,
          started_at: '2026-12-24T02:15:00Z',
          updated_at: '2026-12-24T02:15:00Z',
          progress: {
            seed: 0,
            seed_idx: 1,
            total_seeds: 1,
            processed_images: 64,
            total_images: 960,
            corruption: 'gaussian_noise',
            baseline: 62.7,
            proposal: 64.15,
          },
          seed_results: [],
          multi_seed_mean: null,
        }),
      })
    })
    await page.route(`${mockBackendUrl}/api/jobs/repro/${mockJobId}`, async (route) => {
      pollCount += 1
      if (pollCount === 2) {
        await route.abort('internetdisconnected')
        return
      }
      if (pollCount >= 3) {
        await route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            job_id: mockJobId,
            status: 'completed',
            dataset: 'cifar100',
            setting: 'Continuous Shift',
            seeds: [0],
            samples_per_corruption: 512,
            started_at: '2026-12-24T02:15:00Z',
            updated_at: '2026-12-24T02:15:06Z',
            finished_at: '2026-12-24T02:15:06Z',
            progress: null,
            seed_results: [
              {
                seed: 0,
                baseline: 62.71,
                proposal: 64.16,
                elapsed_s: 3.2,
                samples_per_corruption: 512,
                total_images: 960,
              },
            ],
            multi_seed_mean: null,
          }),
        })
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          job_id: mockJobId,
          status: 'running',
          dataset: 'cifar100',
          setting: 'Continuous Shift',
          seeds: [0],
          samples_per_corruption: 512,
          started_at: '2026-12-24T02:15:00Z',
          updated_at: '2026-12-24T02:15:02Z',
          progress: {
            seed: 0,
            seed_idx: 1,
            total_seeds: 1,
            processed_images: 128,
            total_images: 960,
            corruption: 'gaussian_noise',
            baseline: 62.7,
            proposal: 64.15,
          },
          seed_results: [],
          multi_seed_mean: null,
        }),
      })
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })
    await page.getByRole('button', { name: 'Kiểm chứng tiêu chí đánh giá' }).click()

    // No offline snapshot for Criteria 1 & 2A; Tier 1 log check for Criterion 2B still visible
    await expect(page.getByTestId('verify-selection-section')).toBeVisible()
    await expect(page.getByText('Verified Snapshot (Offline)')).toHaveCount(0)
    await expect(page.getByTestId('selection-pass-badge')).toHaveCount(0)
    await expect(page.getByTestId('prebn-pass-badge')).toHaveCount(0)
    await expect(page.getByTestId('verify-repro-section')).toContainText('62.71%')
    await expect(page.getByTestId('verify-repro-section')).toContainText('64.16%')

    // Connect mock backend and run live random verification buttons
    await page.getByPlaceholder(/trycloudflare\.com/i).fill(mockBackendUrl)
    await page.getByRole('button', { name: 'Kiểm tra kết nối' }).click()
    await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()

    // First click on Criterion 1 -> Run #1, gaussian_noise, thumbnails visible
    await page.getByTestId('run-verify-selection-btn').click()
    await expect(page.getByTestId('selection-pass-badge')).toContainText('ĐẠT')
    await expect(page.getByTestId('verify-selection-section')).toContainText('Run #1')
    await expect(page.getByTestId('verify-selection-section')).toContainText('gaussian_noise')
    await expect(page.getByTestId('verify-selection-section')).toContainText('[0, 1, 2]')
    await expect(page.getByTestId('verify-selection-section')).toContainText('[30, 31, 32]')
    await expect(page.getByTestId('verify-selection-section').locator('img[src^="data:image/webp;base64,"]')).toHaveCount(6)

    // Second click on Criterion 1 -> Run #2, snow, new indices
    await page.getByTestId('run-verify-selection-btn').click()
    await expect(page.getByTestId('verify-selection-section')).toContainText('Run #2')
    await expect(page.getByTestId('verify-selection-section')).toContainText('snow')
    await expect(page.getByTestId('verify-selection-section')).toContainText('[4, 5, 6]')
    await expect(page.getByTestId('verify-selection-section')).toContainText('[40, 41, 42]')

    // Run Criterion 2A -> Run #1, per-batch table
    await page.getByTestId('run-verify-prebn-btn').click()
    await expect(page.getByTestId('prebn-pass-badge')).toContainText('ĐẠT')
    await expect(page.getByTestId('verify-repro-section')).toContainText('Run #1')
    await expect(page.getByTestId('verify-repro-section')).toContainText('fog')
    await expect(page.getByTestId('verify-repro-section')).toContainText('0.000000')
    await expect(page.getByTestId('verify-repro-section')).toContainText('42.1250')

    await page.getByLabel('Chọn số ảnh mỗi nhiễu').selectOption('512')
    await page.getByTestId('run-live-repro-btn').click()
    await expect(page.getByTestId('verify-repro-section')).toContainText(mockJobId)
    await expect(page.getByTestId('repro-reconnecting-banner')).toBeVisible({ timeout: 6000 })
    await expect(page.getByTestId('repro-reconnecting-banner')).toHaveCount(0, { timeout: 6000 })
    await expect(page.getByTestId('verify-repro-section')).toContainText('BiTTA gốc Live')
    await expect(page.getByTestId('verify-repro-section')).toContainText('+0.00%')

    expect(consoleErrors.filter((e) => !e.includes('ERR_INTERNET_DISCONNECTED'))).toEqual([])
    expect(pageErrors).toEqual([])
  })
})
