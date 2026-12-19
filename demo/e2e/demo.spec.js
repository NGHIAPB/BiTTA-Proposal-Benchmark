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

    await page.goto('/', { waitUntil: 'networkidle' })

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
    await page.goto('/', { waitUntil: 'networkidle' })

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
    await page.goto('/', { waitUntil: 'networkidle' })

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
    await page.goto('/', { waitUntil: 'networkidle' })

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
    await page.goto('/', { waitUntil: 'networkidle' })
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

    await page.goto('/', { waitUntil: 'networkidle' })
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()

    await expect(page.getByText('Real-Time GPU Backend Connection (FastAPI + SSE)')).toBeVisible()
    await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')
    await page.getByRole('button', { name: 'Check Health' }).click()
    await expect(page.getByText('Tesla T4', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: 'Fast 512 imgs' }).click()
    await page.getByRole('button', { name: 'Start Live Run' }).click()

    await expect(page.getByText('68.75%')).toBeVisible()
    await expect(page.getByText('64.06%')).toBeVisible()
    await expect(page.getByText('+4.69%')).toBeVisible()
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
    await page.goto('/', { waitUntil: 'networkidle' })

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
    await page.goto('/', { waitUntil: 'networkidle' })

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

    await page.goto('/', { waitUntil: 'networkidle' })
    await page.getByRole('button', { name: /Live GPU Stream/i }).click()
    await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')

    await page.getByRole('button', { name: 'ImageNet-C (1,000 cls)' }).click()
    await expect(page.getByText('No checkpoint needed')).toBeVisible()
    await expect(page.getByLabel('Samples / Corruption')).toHaveValue('256')

    await page.getByRole('button', { name: 'Start Live Run' }).click()

    await expect(page.getByText('31.25%', { exact: true })).toBeVisible()
    expect(capturedStreamUrl).toContain('dataset=imagenet_c')
    await expect(page.getByText('28.13%', { exact: true })).toBeVisible()
    await expect(page.getByText('+3.12%')).toBeVisible()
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

    await page.goto('/', { waitUntil: 'networkidle' })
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
})
