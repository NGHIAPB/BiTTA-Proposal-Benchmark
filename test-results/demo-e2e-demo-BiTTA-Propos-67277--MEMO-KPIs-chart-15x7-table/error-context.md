# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: demo\e2e\demo.spec.js >> BiTTA-Proposal CIFAR-100-C Web Demo E2E >> 4. Fully TTA (7 Methods including MEMO) KPIs, chart & 15x7 table
- Location: demo\e2e\demo.spec.js:111:3

# Error details

```
Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
Call log:
  - navigating to "/", waiting until "networkidle"

```

# Test source

```ts
  14  |     page.on('pageerror', (err) => {
  15  |       pageErrors.push(err.message)
  16  |     })
  17  | 
  18  |     const dataStatuses = {}
  19  |     page.on('response', (res) => {
  20  |       const url = res.url()
  21  |       if (url.includes('/data/continuous.json')) dataStatuses.continuous = res.status()
  22  |       if (url.includes('/data/fully.json')) dataStatuses.fully = res.status()
  23  |       if (url.includes('/data/samples.json')) dataStatuses.samples = res.status()
  24  |       if (res.status() >= 400 && !url.includes('favicon.ico')) {
  25  |         badResponses.push(`${res.status()} ${url}`)
  26  |       }
  27  |     })
  28  | 
  29  |     await page.goto('/', { waitUntil: 'networkidle' })
  30  | 
  31  |     await expect(page.getByRole('heading', { name: 'BiTTA-Proposal' })).toBeVisible()
  32  |     await expect(page.getByText('Test-Time Adaptation Benchmark', { exact: true })).toBeVisible()
  33  |     await expect(page.getByText('Verified Log Replay · Severity 5')).toBeVisible()
  34  | 
  35  |     expect(dataStatuses.continuous).toBe(200)
  36  |     expect(dataStatuses.fully).toBe(200)
  37  |     expect(dataStatuses.samples).toBe(200)
  38  |     expect(badResponses).toEqual([])
  39  |     expect(consoleErrors).toEqual([])
  40  |     expect(pageErrors).toEqual([])
  41  |   })
  42  | 
  43  |   test('2. Continuous Shift controls, KPIs, 6-method chart, playback & corruption jump', async ({
  44  |     page,
  45  |   }) => {
  46  |     await page.goto('/', { waitUntil: 'networkidle' })
  47  | 
  48  |     await expect(page.getByText('64.16%')).toBeVisible()
  49  |     await expect(page.getByText('+1.45%').first()).toBeVisible()
  50  |     await expect(page.getByText('149,760 / 149,760 images processed')).toBeVisible()
  51  | 
  52  |     // 6 method trajectories rendered inside the Recharts line chart
  53  |     const lineCurves = page.locator('.recharts-line-curve')
  54  |     await expect(lineCurves).toHaveCount(6)
  55  | 
  56  |     // Reset to Frame 1/240 then Play & Pause
  57  |     await page.getByRole('button', { name: 'Reset' }).click()
  58  |     await expect(page.getByText('Domain 1/15 · Frame 1/240')).toBeVisible()
  59  | 
  60  |     await page.getByRole('button', { name: 'Play Stream' }).click()
  61  |     await page.waitForTimeout(700)
  62  |     await page.getByRole('button', { name: 'Pause Stream' }).click()
  63  |     await expect(page.getByText('Domain 1/15 · Frame 1/240')).not.toBeVisible()
  64  | 
  65  |     // Jump to Gaussian Noise & JPEG Compression pills
  66  |     await page.getByRole('button', { name: '1.Gauss' }).click()
  67  |     await expect(page.getByText('Domain 1/15 · Frame 16/240')).toBeVisible()
  68  | 
  69  |     await page.getByRole('button', { name: '15.JPEG' }).click()
  70  |     await expect(page.getByText('Domain 15/15 · Frame 240/240')).toBeVisible()
  71  | 
  72  |     // Switch metric mode and seed view
  73  |     await page.getByRole('button', { name: 'Per-Corruption Online (%)' }).click()
  74  |     await page.getByRole('button', { name: 'Seed 0' }).click()
  75  |     await page.getByRole('button', { name: 'Cumulative Mean (%)' }).click()
  76  |     await page.getByRole('button', { name: '3-Seed Mean' }).click()
  77  |   })
  78  | 
  79  |   test('3. Authentic CIFAR-100-C WebP images, prediction filters & inspection modal', async ({
  80  |     page,
  81  |   }) => {
  82  |     await page.goto('/', { waitUntil: 'networkidle' })
  83  | 
  84  |     const sampleImgs = page.locator('img[src*="data/images/"]')
  85  |     await expect(sampleImgs.first()).toBeVisible()
  86  |     const imgCount = await sampleImgs.count()
  87  |     expect(imgCount).toBeGreaterThan(0)
  88  | 
  89  |     // Confirm every visible CIFAR-100-C image loaded properly
  90  |     for (let i = 0; i < imgCount; i++) {
  91  |       const ok = await sampleImgs.nth(i).evaluate((el) => el.complete && el.naturalWidth > 0)
  92  |       expect(ok).toBe(true)
  93  |     }
  94  | 
  95  |     // Exercise sample filters
  96  |     await page.getByRole('button', { name: 'TENT*/EATA* Collapse Cases' }).click()
  97  |     await expect(sampleImgs.first()).toBeVisible()
  98  |     await page.getByRole('button', { name: 'All Stream Samples' }).click()
  99  |     await expect(sampleImgs.first()).toBeVisible()
  100 |     await page.getByRole('button', { name: 'Proposal Wins vs Original BiTTA' }).click()
  101 |     await expect(sampleImgs.first()).toBeVisible()
  102 | 
  103 |     // Open inspection modal from the first sample card
  104 |     await sampleImgs.first().locator('xpath=ancestor::button').click()
  105 |     await expect(page.getByText('Ground Truth Label')).toBeVisible()
  106 |     await expect(page.getByRole('button', { name: 'Close sample modal' })).toBeVisible()
  107 |     await page.getByRole('button', { name: 'Close sample modal' }).click()
  108 |     await expect(page.getByText('Ground Truth Label')).not.toBeVisible()
  109 |   })
  110 | 
  111 |   test('4. Fully TTA (7 Methods including MEMO) KPIs, chart & 15x7 table', async ({
  112 |     page,
  113 |   }) => {
> 114 |     await page.goto('/', { waitUntil: 'networkidle' })
      |                ^ Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
  115 | 
  116 |     await page.getByRole('button', { name: 'Fully TTA (7 Methods)' }).click()
  117 | 
  118 |     await expect(page.getByText('59.96%')).toBeVisible()
  119 |     await expect(page.getByText('+0.38%')).toBeVisible()
  120 |     await expect(page.getByText('58.92% / 57.57% / 53.78%')).toBeVisible()
  121 |     await expect(page.getByText('34.18%')).toBeVisible()
  122 |     await expect(page.getByText('23.80%')).toBeVisible()
  123 | 
  124 |     // BarChart rendered
  125 |     await expect(page.locator('.recharts-bar-rectangle').first()).toBeVisible()
  126 | 
  127 |     // Table has 15 rows by default
  128 |     const rows = page.locator('tbody tr')
  129 |     await expect(rows).toHaveCount(15)
  130 |     await expect(page.getByText('Mean ± Std (3 Seeds)')).toBeVisible()
  131 | 
  132 |     // Filter by Noise (3 corruptions) then reset to All (15)
  133 |     await page.getByRole('button', { name: 'Noise', exact: true }).click()
  134 |     await expect(rows).toHaveCount(3)
  135 |     await page.getByRole('button', { name: 'All', exact: true }).click()
  136 |     await expect(rows).toHaveCount(15)
  137 |   })
  138 | 
  139 |   test('5. Responsive layout has no horizontal page overflow on desktop and mobile', async ({
  140 |     page,
  141 |   }) => {
  142 |     await page.setViewportSize({ width: 1440, height: 900 })
  143 |     await page.goto('/', { waitUntil: 'networkidle' })
  144 |     const desktopOverflow = await page.evaluate(
  145 |       () => document.documentElement.scrollWidth > window.innerWidth + 1
  146 |     )
  147 |     expect(desktopOverflow).toBe(false)
  148 | 
  149 |     await page.setViewportSize({ width: 375, height: 812 })
  150 |     await page.waitForTimeout(200)
  151 |     const mobileOverflow = await page.evaluate(
  152 |       () => document.documentElement.scrollWidth > window.innerWidth + 1
  153 |     )
  154 |     expect(mobileOverflow).toBe(false)
  155 |   })
  156 | 
  157 |   test('6. Live GPU Stream tab connects, checks health, and renders SSE stream', async ({
  158 |     page,
  159 |   }) => {
  160 |     const consoleErrors = []
  161 |     const pageErrors = []
  162 |     page.on('console', (msg) => {
  163 |       if (msg.type() === 'error') consoleErrors.push(msg.text())
  164 |     })
  165 |     page.on('pageerror', (err) => {
  166 |       pageErrors.push(err.message)
  167 |     })
  168 | 
  169 |     const TINY_WEBP =
  170 |       'data:image/webp;base64,UklGRjAAAABXRUJQVlA4ICQAAABQAQCdASoCAAIAAUAmJaAABOOAAPDP//d5v/+3m//7eb/fkAA='
  171 | 
  172 |     await page.route('**/api/health', async (route) => {
  173 |       await route.fulfill({
  174 |         status: 200,
  175 |         contentType: 'application/json',
  176 |         headers: { 'Access-Control-Allow-Origin': '*' },
  177 |         body: JSON.stringify({
  178 |           status: 'ok',
  179 |           device: 'cuda:0 (Tesla T4)',
  180 |           cuda_available: true,
  181 |           gpu_name: 'Tesla T4',
  182 |           weights_available: { '0': true, '1': true, '2': true },
  183 |           supported_corruptions: ['gaussian_noise', 'shot_noise', 'defocus_blur', 'snow'],
  184 |           supported_methods: ['bitta_proposal', 'bitta_baseline'],
  185 |         }),
  186 |       })
  187 |     })
  188 | 
  189 |     const makeSamples = (correctFlags) =>
  190 |       correctFlags.map((ok, i) => ({
  191 |         img_b64: TINY_WEBP,
  192 |         gt_idx: i,
  193 |         gt_name: ['beaver', 'dolphin', 'otter'][i],
  194 |         pred_idx: ok ? i : i + 10,
  195 |         pred_name: ok ? ['beaver', 'dolphin', 'otter'][i] : ['rose', 'tulip', 'oak'][i],
  196 |         is_correct: ok,
  197 |       }))
  198 | 
  199 |     const sseBody = [
  200 |       `event: meta\ndata: ${JSON.stringify({
  201 |         device: 'cuda:0 (Tesla T4)',
  202 |         cuda_available: true,
  203 |         gpu_name: 'Tesla T4',
  204 |         dataset: 'CIFAR-100-C (Severity 5)',
  205 |         seed: 0,
  206 |         reset_per_corruption: false,
  207 |         setting: 'Continuous Shift',
  208 |         corruptions: ['gaussian_noise', 'shot_noise'],
  209 |         methods: ['bitta_proposal', 'bitta_baseline'],
  210 |         samples_per_corruption: 128,
  211 |         batches_per_corruption: 2,
  212 |         total_batches: 4,
  213 |         total_images: 256,
  214 |         batch_size: 64,
```