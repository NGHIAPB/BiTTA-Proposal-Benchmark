# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: demo\e2e\demo.spec.js >> BiTTA-Proposal CIFAR-100-C Web Demo E2E >> 8. Fully TTA Per-Corruption Online Replay Stream plays and renders samples
- Location: demo\e2e\demo.spec.js:362:3

# Error details

```
Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
Call log:
  - navigating to "/", waiting until "networkidle"

```

# Test source

```ts
  265 |         metrics: {
  266 |           bitta_proposal: {
  267 |             cum_acc: 68.75,
  268 |             batch_acc: 75.0,
  269 |             num_correct_mem: 4,
  270 |             num_wrong_mem: 2,
  271 |             platt_a: 1.425,
  272 |             platt_b: -0.312,
  273 |             platt_fitted: true,
  274 |             platt_n_pairs: 24,
  275 |             sel_mean_conf: 0.482,
  276 |           },
  277 |           bitta_baseline: {
  278 |             cum_acc: 64.06,
  279 |             batch_acc: 67.19,
  280 |             num_correct_mem: 2,
  281 |             num_wrong_mem: 4,
  282 |             platt_a: null,
  283 |             platt_b: null,
  284 |             platt_fitted: null,
  285 |             platt_n_pairs: null,
  286 |             sel_mean_conf: null,
  287 |           },
  288 |         },
  289 |         queried_samples: {
  290 |           bitta_proposal: makeSamples([true, true, false]),
  291 |           bitta_baseline: makeSamples([false, true, false]),
  292 |         },
  293 |       })}`,
  294 |       `event: done\ndata: ${JSON.stringify({
  295 |         total_batches: 2,
  296 |         total_images: 128,
  297 |         elapsed_s: 1.2,
  298 |         final_cum_acc: { bitta_proposal: 68.75, bitta_baseline: 64.06 },
  299 |       })}`,
  300 |       '',
  301 |     ].join('\n\n')
  302 | 
  303 |     await page.route('**/api/live/stream*', async (route) => {
  304 |       await route.fulfill({
  305 |         status: 200,
  306 |         contentType: 'text/event-stream; charset=utf-8',
  307 |         headers: {
  308 |           'Access-Control-Allow-Origin': '*',
  309 |           'Cache-Control': 'no-cache',
  310 |         },
  311 |         body: sseBody,
  312 |       })
  313 |     })
  314 | 
  315 |     await page.goto('/', { waitUntil: 'networkidle' })
  316 |     await page.getByRole('button', { name: /Live GPU Stream/i }).click()
  317 | 
  318 |     await expect(page.getByText('Real-Time GPU Backend Connection (FastAPI + SSE)')).toBeVisible()
  319 |     await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')
  320 |     await page.getByRole('button', { name: 'Check Health' }).click()
  321 |     await expect(page.getByText('Tesla T4', { exact: true })).toBeVisible()
  322 | 
  323 |     await page.getByRole('button', { name: 'Fast 512 imgs' }).click()
  324 |     await page.getByRole('button', { name: 'Start Live Run' }).click()
  325 | 
  326 |     await expect(page.getByText('68.75%')).toBeVisible()
  327 |     await expect(page.getByText('64.06%')).toBeVisible()
  328 |     await expect(page.getByText('+4.69%')).toBeVisible()
  329 |     await expect(page.getByText('a=1.425 · b=-0.312')).toBeVisible()
  330 |     await expect(page.getByText('Active', { exact: true })).toBeVisible()
  331 |     await expect(page.getByText('Completed in 1.2s')).toBeVisible()
  332 | 
  333 |     await expect(page.locator('.recharts-line-curve')).toHaveCount(2)
  334 |     const liveImgs = page.locator('img[src^="data:image/webp;base64,"]')
  335 |     await expect(liveImgs).toHaveCount(6)
  336 | 
  337 |     expect(consoleErrors).toEqual([])
  338 |     expect(pageErrors).toEqual([])
  339 |   })
  340 | 
  341 |   test('7. Tiny-ImageNet-C Continuous Replay switches cleanly and loads WebP samples', async ({
  342 |     page,
  343 |   }) => {
  344 |     await page.goto('/', { waitUntil: 'networkidle' })
  345 | 
  346 |     await page.getByRole('button', { name: 'Tiny-ImageNet-C (200 classes)' }).click()
  347 | 
  348 |     await expect(page.getByText('42.11%', { exact: true })).toBeVisible()
  349 |     await expect(page.getByText('+1.23%', { exact: true }).first()).toBeVisible()
  350 |     await expect(page.locator('.recharts-line-curve')).toHaveCount(6)
  351 | 
  352 |     const tinyImgs = page.locator('img[src*="data/images_tiny/"]')
  353 |     await expect(tinyImgs.first()).toBeVisible()
  354 |     const count = await tinyImgs.count()
  355 |     expect(count).toBeGreaterThan(0)
  356 |     for (let i = 0; i < count; i++) {
  357 |       const ok = await tinyImgs.nth(i).evaluate((el) => el.complete && el.naturalWidth > 0)
  358 |       expect(ok).toBe(true)
  359 |     }
  360 |   })
  361 | 
  362 |   test('8. Fully TTA Per-Corruption Online Replay Stream plays and renders samples', async ({
  363 |     page,
  364 |   }) => {
> 365 |     await page.goto('/', { waitUntil: 'networkidle' })
      |                ^ Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
  366 | 
  367 |     await page.getByRole('button', { name: 'Fully TTA (7 Methods)' }).click()
  368 |     await expect(
  369 |       page.getByText('Per-Corruption Online Replay Stream (CIFAR-100-C Fully TTA)')
  370 |     ).toBeVisible()
  371 | 
  372 |     await page.getByRole('button', { name: '8.Snow' }).click()
  373 |     await page.getByRole('button', { name: 'Reset Domain' }).click()
  374 |     await expect(page.getByText(/Batch 1\/156/)).toBeVisible()
  375 | 
  376 |     await page.getByRole('button', { name: 'Play Domain' }).click()
  377 |     await page.waitForTimeout(400)
  378 |     await page.getByRole('button', { name: 'Pause Domain' }).click()
  379 | 
  380 |     await expect(page.locator('.recharts-line-curve')).toHaveCount(6)
  381 |     const sampleImgs = page.locator('img[src*="data/images/"]')
  382 |     await expect(sampleImgs.first()).toBeVisible()
  383 |     const ok = await sampleImgs.first().evaluate((el) => el.complete && el.naturalWidth > 0)
  384 |     expect(ok).toBe(true)
  385 |   })
  386 | 
  387 |   test('9. Live GPU Stream supports ImageNet-C (1,000 cls) dataset selection and SSE request', async ({
  388 |     page,
  389 |   }) => {
  390 |     const consoleErrors = []
  391 |     const pageErrors = []
  392 |     page.on('console', (msg) => {
  393 |       if (msg.type() === 'error') consoleErrors.push(msg.text())
  394 |     })
  395 |     page.on('pageerror', (err) => {
  396 |       pageErrors.push(err.message)
  397 |     })
  398 | 
  399 |     const TINY_WEBP =
  400 |       'data:image/webp;base64,UklGRjAAAABXRUJQVlA4ICQAAABQAQCdASoCAAIAAUAmJaAABOOAAPDP//d5v/+3m//7eb/fkAA='
  401 | 
  402 |     let capturedStreamUrl = ''
  403 |     await page.route('**/api/live/stream*', async (route) => {
  404 |       capturedStreamUrl = route.request().url()
  405 |       const sseBody = [
  406 |         `event: meta\ndata: ${JSON.stringify({
  407 |           device: 'cuda:0 (Tesla T4)',
  408 |           cuda_available: true,
  409 |           gpu_name: 'Tesla T4',
  410 |           dataset: 'imagenet_c',
  411 |           dataset_name: 'ImageNet-C (Severity 5)',
  412 |           num_classes: 1000,
  413 |           img_size: 224,
  414 |           seed: 0,
  415 |           reset_per_corruption: false,
  416 |           setting: 'Continuous Shift',
  417 |           corruptions: ['gaussian_noise'],
  418 |           methods: ['bitta_proposal', 'bitta_baseline'],
  419 |           samples_per_corruption: 256,
  420 |           batches_per_corruption: 4,
  421 |           total_batches: 4,
  422 |           total_images: 256,
  423 |           batch_size: 64,
  424 |         })}`,
  425 |         `event: batch\ndata: ${JSON.stringify({
  426 |           batch_idx: 0,
  427 |           local_batch_idx: 0,
  428 |           total_batches: 4,
  429 |           corruption: 'gaussian_noise',
  430 |           corruption_idx: 0,
  431 |           images_processed: 64,
  432 |           total_images: 256,
  433 |           batch_time_ms: 510.0,
  434 |           elapsed_s: 0.51,
  435 |           metrics: {
  436 |             bitta_proposal: {
  437 |               cum_acc: 31.25,
  438 |               batch_acc: 31.25,
  439 |               num_correct_mem: 1,
  440 |               num_wrong_mem: 2,
  441 |               platt_a: 1.0,
  442 |               platt_b: 0.0,
  443 |               platt_fitted: false,
  444 |               platt_n_pairs: 3,
  445 |               sel_mean_conf: 0.19,
  446 |             },
  447 |             bitta_baseline: {
  448 |               cum_acc: 28.13,
  449 |               batch_acc: 28.13,
  450 |               num_correct_mem: 1,
  451 |               num_wrong_mem: 2,
  452 |               platt_a: null,
  453 |               platt_b: null,
  454 |               platt_fitted: null,
  455 |               platt_n_pairs: null,
  456 |               sel_mean_conf: null,
  457 |             },
  458 |           },
  459 |           queried_samples: {
  460 |             bitta_proposal: [
  461 |               { img_b64: TINY_WEBP, gt_idx: 1, gt_name: 'goldfish', pred_idx: 1, pred_name: 'goldfish', is_correct: true },
  462 |               { img_b64: TINY_WEBP, gt_idx: 291, gt_name: 'lion', pred_idx: 292, pred_name: 'tiger', is_correct: false },
  463 |               { img_b64: TINY_WEBP, gt_idx: 817, gt_name: 'sports car', pred_idx: 817, pred_name: 'sports car', is_correct: true },
  464 |             ],
  465 |             bitta_baseline: [
```