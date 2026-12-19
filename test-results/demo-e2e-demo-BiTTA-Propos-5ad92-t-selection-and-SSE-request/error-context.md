# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: demo\e2e\demo.spec.js >> BiTTA-Proposal CIFAR-100-C Web Demo E2E >> 9. Live GPU Stream supports ImageNet-C (1,000 cls) dataset selection and SSE request
- Location: demo\e2e\demo.spec.js:387:3

# Error details

```
Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
Call log:
  - navigating to "/", waiting until "networkidle"

```

# Test source

```ts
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
  466 |               { img_b64: TINY_WEBP, gt_idx: 1, gt_name: 'goldfish', pred_idx: 2, pred_name: 'great white shark', is_correct: false },
  467 |               { img_b64: TINY_WEBP, gt_idx: 291, gt_name: 'lion', pred_idx: 291, pred_name: 'lion', is_correct: true },
  468 |               { img_b64: TINY_WEBP, gt_idx: 817, gt_name: 'sports car', pred_idx: 751, pred_name: 'racer', is_correct: false },
  469 |             ],
  470 |           },
  471 |         })}`,
  472 |         `event: done\ndata: ${JSON.stringify({
  473 |           total_batches: 1,
  474 |           total_images: 64,
  475 |           elapsed_s: 0.6,
  476 |           final_cum_acc: { bitta_proposal: 31.25, bitta_baseline: 28.13 },
  477 |         })}`,
  478 |         '',
  479 |       ].join('\n\n')
  480 | 
  481 |       await route.fulfill({
  482 |         status: 200,
  483 |         contentType: 'text/event-stream; charset=utf-8',
  484 |         headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache' },
  485 |         body: sseBody,
  486 |       })
  487 |     })
  488 | 
> 489 |     await page.goto('/', { waitUntil: 'networkidle' })
      |                ^ Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
  490 |     await page.getByRole('button', { name: /Live GPU Stream/i }).click()
  491 |     await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')
  492 | 
  493 |     await page.getByRole('button', { name: 'ImageNet-C (1,000 cls)' }).click()
  494 |     await expect(page.getByText('No checkpoint needed')).toBeVisible()
  495 |     await expect(page.getByLabel('Samples / Corruption')).toHaveValue('256')
  496 | 
  497 |     await page.getByRole('button', { name: 'Start Live Run' }).click()
  498 | 
  499 |     await expect(page.getByText('31.25%', { exact: true })).toBeVisible()
  500 |     expect(capturedStreamUrl).toContain('dataset=imagenet_c')
  501 |     await expect(page.getByText('28.13%', { exact: true })).toBeVisible()
  502 |     await expect(page.getByText('+3.12%')).toBeVisible()
  503 |     await expect(page.getByText('sports car').first()).toBeVisible()
  504 | 
  505 |     expect(consoleErrors).toEqual([])
  506 |     expect(pageErrors).toEqual([])
  507 |   })
  508 | 
  509 |   test('10. Live GPU Stream renders 5 Application datasets (no GTSRB), Continuous Only & PlantDoc', async ({
  510 |     page,
  511 |   }) => {
  512 |     const consoleErrors = []
  513 |     const pageErrors = []
  514 |     page.on('console', (msg) => {
  515 |       if (msg.type() === 'error') consoleErrors.push(msg.text())
  516 |     })
  517 |     page.on('pageerror', (err) => {
  518 |       pageErrors.push(err.message)
  519 |     })
  520 | 
  521 |     let capturedStreamUrl = ''
  522 |     await page.route('**/api/live/stream*', async (route) => {
  523 |       capturedStreamUrl = route.request().url()
  524 |       const sseBody = [
  525 |         `event: meta\ndata: ${JSON.stringify({
  526 |           device: 'cuda:0 (Tesla T4)',
  527 |           cuda_available: true,
  528 |           gpu_name: 'Tesla T4',
  529 |           dataset: 'plantdoc',
  530 |           dataset_name: 'PlantVillage → PlantDoc (Natural Field Shift)',
  531 |           num_classes: 28,
  532 |           img_size: 224,
  533 |           seed: 0,
  534 |           reset_per_corruption: false,
  535 |           setting: 'Continuous Shift',
  536 |           corruptions: ['field_natural'],
  537 |           methods: ['bitta_proposal', 'bitta_baseline'],
  538 |           samples_per_corruption: 512,
  539 |           batches_per_corruption: 8,
  540 |           total_batches: 8,
  541 |           total_images: 512,
  542 |           batch_size: 64,
  543 |         })}`,
  544 |         `event: done\ndata: ${JSON.stringify({
  545 |           total_batches: 0,
  546 |           total_images: 0,
  547 |           elapsed_s: 0.1,
  548 |           final_cum_acc: { bitta_proposal: 0.0, bitta_baseline: 0.0 },
  549 |         })}`,
  550 |         '',
  551 |       ].join('\n\n')
  552 |       await route.fulfill({
  553 |         status: 200,
  554 |         contentType: 'text/event-stream; charset=utf-8',
  555 |         headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache' },
  556 |         body: sseBody,
  557 |       })
  558 |     })
  559 | 
  560 |     await page.goto('/', { waitUntil: 'networkidle' })
  561 |     await page.getByRole('button', { name: /Live GPU Stream/i }).click()
  562 | 
  563 |     await expect(page.getByRole('button', { name: 'Food-101 (101 cls)' })).toBeVisible()
  564 |     await expect(page.getByRole('button', { name: 'GTSRB Signs (43 cls)' })).toHaveCount(0)
  565 |     await expect(page.getByRole('button', { name: 'RESISC45 Satellite (45 cls)' })).toBeVisible()
  566 |     await expect(page.getByRole('button', { name: 'PlantVillage → PlantDoc (28 cls)' })).toBeVisible()
  567 |     await expect(page.getByRole('button', { name: 'PathMNIST Medical (9 cls)' })).toBeVisible()
  568 |     await expect(page.getByRole('button', { name: 'Stanford Cars (196 cls)' })).toBeVisible()
  569 | 
  570 |     await page.getByRole('button', { name: 'PlantVillage → PlantDoc (28 cls)' }).click()
  571 |     await expect(
  572 |       page.getByText('Natural Domain Shift: PlantVillage (Lab) → PlantDoc (Field, 28 matched classes)')
  573 |     ).toBeVisible()
  574 |     await expect(page.getByRole('button', { name: 'Fully TTA', exact: true })).toBeDisabled()
  575 | 
  576 |     await page.getByLabel('Backend URL').fill('http://127.0.0.1:8000')
  577 |     await page.getByRole('button', { name: 'Start Live Run' }).click()
  578 | 
  579 |     await expect(page.getByText('Completed in 0.1s')).toBeVisible()
  580 |     expect(capturedStreamUrl).toContain('dataset=plantdoc')
  581 |     expect(capturedStreamUrl).toContain('corruptions=field_natural')
  582 |     expect(capturedStreamUrl).toContain('reset_per_corruption=false')
  583 | 
  584 |     expect(consoleErrors).toEqual([])
  585 |     expect(pageErrors).toEqual([])
  586 |   })
  587 | 
  588 |   test('11. Live GPU Stream auto-detects backend URL via Magic Link and GitHub Gist API', async ({
  589 |     page,
```