# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: demo\e2e\demo.spec.js >> BiTTA-Proposal CIFAR-100-C Web Demo E2E >> 11. Live GPU Stream auto-detects backend URL via Magic Link and GitHub Gist API
- Location: demo\e2e\demo.spec.js:588:3

# Error details

```
Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
Call log:
  - navigating to "/?tab=live&backend=http://127.0.0.1:8000", waiting until "networkidle"

```

# Test source

```ts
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
  590 |   }) => {
  591 |     const consoleErrors = []
  592 |     const pageErrors = []
  593 |     page.on('console', (msg) => {
  594 |       if (msg.type() === 'error') consoleErrors.push(msg.text())
  595 |     })
  596 |     page.on('pageerror', (err) => {
  597 |       pageErrors.push(err.message)
  598 |     })
  599 | 
  600 |     await page.route('https://api.github.com/gists/demo-gist-id', async (route) => {
  601 |       await route.fulfill({
  602 |         status: 200,
  603 |         contentType: 'application/json',
  604 |         headers: { 'Access-Control-Allow-Origin': '*' },
  605 |         body: JSON.stringify({
  606 |           files: {
  607 |             'live_backend.json': {
  608 |               content: JSON.stringify({
  609 |                 backend_url: 'https://auto-demo.trycloudflare.com',
  610 |                 gpu: 'NVIDIA L4',
  611 |               }),
  612 |             },
  613 |           },
  614 |         }),
  615 |       })
  616 |     })
  617 | 
  618 |     await page.route('**/api/health', async (route) => {
  619 |       await route.fulfill({
  620 |         status: 200,
  621 |         contentType: 'application/json',
  622 |         headers: { 'Access-Control-Allow-Origin': '*' },
  623 |         body: JSON.stringify({
  624 |           status: 'ok',
  625 |           device: 'cuda:0 (NVIDIA L4)',
  626 |           cuda_available: true,
  627 |           gpu_name: 'NVIDIA L4',
  628 |           weights_available: { '0': true, '1': true, '2': true },
  629 |           supported_corruptions: ['gaussian_noise'],
  630 |           supported_methods: ['bitta_proposal', 'bitta_baseline'],
  631 |         }),
  632 |       })
  633 |     })
  634 | 
  635 |     // 1) Magic Link (?tab=live&backend=...)
> 636 |     await page.goto('/?tab=live&backend=http://127.0.0.1:8000', { waitUntil: 'networkidle' })
      |                ^ Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
  637 |     await expect(page.getByText('Real-Time GPU Backend Connection (FastAPI + SSE)')).toBeVisible()
  638 |     await expect(page.getByLabel('Backend URL')).toHaveValue('http://127.0.0.1:8000')
  639 |     await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()
  640 |     expect(page.url()).not.toContain('backend=')
  641 | 
  642 |     // 2) GitHub Gist Auto-Detect (?tab=live&gist=demo-gist-id)
  643 |     await page.goto('/?tab=live&gist=demo-gist-id', { waitUntil: 'networkidle' })
  644 |     await expect(page.getByLabel('Backend URL')).toHaveValue('https://auto-demo.trycloudflare.com')
  645 |     await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()
  646 |     expect(page.url()).not.toContain('gist=')
  647 | 
  648 |     expect(consoleErrors).toEqual([])
  649 |     expect(pageErrors).toEqual([])
  650 |   })
  651 | 
  652 |   test('12. Live Log Terminal Drawer and Multi-Run Summary Export work end-to-end', async ({
  653 |     page,
  654 |   }) => {
  655 |     const consoleErrors = []
  656 |     const pageErrors = []
  657 |     page.on('console', (msg) => {
  658 |       if (msg.type() === 'error') consoleErrors.push(msg.text())
  659 |     })
  660 |     page.on('pageerror', (err) => {
  661 |       pageErrors.push(err.message)
  662 |     })
  663 | 
  664 |     const samplePng =
  665 |       'data:image/webp;base64,UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA='
  666 |     const makeSamples = (flags) =>
  667 |       flags.map((ok, i) => ({
  668 |         img_b64: samplePng,
  669 |         gt_idx: i,
  670 |         gt_name: `class_${i}`,
  671 |         pred_idx: ok ? i : i + 1,
  672 |         pred_name: ok ? `class_${i}` : `wrong_${i}`,
  673 |         is_correct: ok,
  674 |       }))
  675 | 
  676 |     await page.route('**/api/health', async (route) => {
  677 |       await route.fulfill({
  678 |         status: 200,
  679 |         contentType: 'application/json',
  680 |         headers: { 'Access-Control-Allow-Origin': '*' },
  681 |         body: JSON.stringify({
  682 |           status: 'ok',
  683 |           device: 'cuda:0 (NVIDIA L4)',
  684 |           cuda_available: true,
  685 |           gpu_name: 'NVIDIA L4',
  686 |           weights_available: { '0': true, '1': true, '2': true },
  687 |           supported_corruptions: ['gaussian_noise', 'snow'],
  688 |           supported_methods: ['bitta_proposal', 'bitta_baseline'],
  689 |         }),
  690 |       })
  691 |     })
  692 | 
  693 |     const sseBody = [
  694 |       `event: log\ndata: ${JSON.stringify({
  695 |         ts: '2026-12-19T08:00:00Z',
  696 |         level: 'info',
  697 |         phase: 'init',
  698 |         message: 'Initializing live run: dataset=CIFAR-100-C | seed=0',
  699 |       })}`,
  700 |       `event: log\ndata: ${JSON.stringify({
  701 |         ts: '2026-12-19T08:00:01Z',
  702 |         level: 'load',
  703 |         phase: 'model',
  704 |         message: 'Loading model for bitta_proposal (cp_last_0.pth.tar)...',
  705 |       })}`,
  706 |       `event: meta\ndata: ${JSON.stringify({
  707 |         device: 'cuda:0 (NVIDIA L4)',
  708 |         cuda_available: true,
  709 |         gpu_name: 'NVIDIA L4',
  710 |         dataset: 'cifar100',
  711 |         dataset_name: 'CIFAR-100-C (Severity 5)',
  712 |         seed: 0,
  713 |         reset_per_corruption: false,
  714 |         setting: 'Continuous Shift',
  715 |         corruptions: ['gaussian_noise', 'snow'],
  716 |         methods: ['bitta_proposal', 'bitta_baseline'],
  717 |         samples_per_corruption: 64,
  718 |         batches_per_corruption: 1,
  719 |         total_batches: 2,
  720 |         total_images: 128,
  721 |         batch_size: 64,
  722 |       })}`,
  723 |       `event: log\ndata: ${JSON.stringify({
  724 |         ts: '2026-12-19T08:00:02Z',
  725 |         level: 'load',
  726 |         phase: 'data',
  727 |         message: 'Loading domain 1/2: gaussian_noise (64 samples)...',
  728 |       })}`,
  729 |       `event: batch\ndata: ${JSON.stringify({
  730 |         batch_idx: 0,
  731 |         local_batch_idx: 0,
  732 |         total_batches: 2,
  733 |         corruption: 'gaussian_noise',
  734 |         corruption_idx: 0,
  735 |         images_processed: 64,
  736 |         total_images: 128,
```