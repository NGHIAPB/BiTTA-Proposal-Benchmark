# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: demo\e2e\demo.spec.js >> BiTTA-Proposal CIFAR-100-C Web Demo E2E >> 12. Live Log Terminal Drawer and Multi-Run Summary Export work end-to-end
- Location: demo\e2e\demo.spec.js:652:3

# Error details

```
Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
Call log:
  - navigating to "/?tab=live&backend=http://127.0.0.1:8000", waiting until "networkidle"

```

# Test source

```ts
  731 |         local_batch_idx: 0,
  732 |         total_batches: 2,
  733 |         corruption: 'gaussian_noise',
  734 |         corruption_idx: 0,
  735 |         images_processed: 64,
  736 |         total_images: 128,
  737 |         batch_time_ms: 210.0,
  738 |         elapsed_s: 0.25,
  739 |         metrics: {
  740 |           bitta_proposal: {
  741 |             cum_acc: 64.06,
  742 |             batch_acc: 64.06,
  743 |             num_correct_mem: 2,
  744 |             num_wrong_mem: 1,
  745 |             platt_a: 1.0,
  746 |             platt_b: 0.0,
  747 |             platt_fitted: false,
  748 |             platt_n_pairs: 3,
  749 |             sel_mean_conf: 0.32,
  750 |           },
  751 |           bitta_baseline: {
  752 |             cum_acc: 60.94,
  753 |             batch_acc: 60.94,
  754 |             num_correct_mem: 1,
  755 |             num_wrong_mem: 2,
  756 |             platt_a: null,
  757 |             platt_b: null,
  758 |             platt_fitted: null,
  759 |             platt_n_pairs: null,
  760 |             sel_mean_conf: null,
  761 |           },
  762 |         },
  763 |         queried_samples: {
  764 |           bitta_proposal: makeSamples([true, false, true]),
  765 |           bitta_baseline: makeSamples([false, false, true]),
  766 |         },
  767 |       })}`,
  768 |       `event: batch\ndata: ${JSON.stringify({
  769 |         batch_idx: 1,
  770 |         local_batch_idx: 0,
  771 |         total_batches: 2,
  772 |         corruption: 'snow',
  773 |         corruption_idx: 1,
  774 |         images_processed: 128,
  775 |         total_images: 128,
  776 |         batch_time_ms: 195.0,
  777 |         elapsed_s: 0.5,
  778 |         metrics: {
  779 |           bitta_proposal: {
  780 |             cum_acc: 70.31,
  781 |             batch_acc: 76.56,
  782 |             num_correct_mem: 4,
  783 |             num_wrong_mem: 2,
  784 |             platt_a: 1.35,
  785 |             platt_b: -0.22,
  786 |             platt_fitted: true,
  787 |             platt_n_pairs: 21,
  788 |             sel_mean_conf: 0.49,
  789 |           },
  790 |           bitta_baseline: {
  791 |             cum_acc: 65.63,
  792 |             batch_acc: 70.31,
  793 |             num_correct_mem: 2,
  794 |             num_wrong_mem: 4,
  795 |             platt_a: null,
  796 |             platt_b: null,
  797 |             platt_fitted: null,
  798 |             platt_n_pairs: null,
  799 |             sel_mean_conf: null,
  800 |           },
  801 |         },
  802 |         queried_samples: {
  803 |           bitta_proposal: makeSamples([true, true, false]),
  804 |           bitta_baseline: makeSamples([false, true, false]),
  805 |         },
  806 |       })}`,
  807 |       `event: log\ndata: ${JSON.stringify({
  808 |         ts: '2026-12-19T08:00:03Z',
  809 |         level: 'ok',
  810 |         phase: 'done',
  811 |         message: 'Run completed in 0.50s (128 imgs) | Proposal=70.31% | Orig=65.63%',
  812 |       })}`,
  813 |       `event: done\ndata: ${JSON.stringify({
  814 |         total_batches: 2,
  815 |         total_images: 128,
  816 |         elapsed_s: 0.5,
  817 |         final_cum_acc: { bitta_proposal: 70.31, bitta_baseline: 65.63 },
  818 |       })}`,
  819 |       '',
  820 |     ].join('\n\n')
  821 | 
  822 |     await page.route('**/api/live/stream*', async (route) => {
  823 |       await route.fulfill({
  824 |         status: 200,
  825 |         contentType: 'text/event-stream; charset=utf-8',
  826 |         headers: { 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache' },
  827 |         body: sseBody,
  828 |       })
  829 |     })
  830 | 
> 831 |     await page.goto('/?tab=live&backend=http://127.0.0.1:8000', { waitUntil: 'networkidle' })
      |                ^ Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
  832 |     await expect(page.getByText('NVIDIA L4', { exact: true })).toBeVisible()
  833 | 
  834 |     // Trigger live run
  835 |     await page.getByRole('button', { name: 'Start Live Run' }).click()
  836 |     await expect(page.getByText('Completed in 0.5s')).toBeVisible()
  837 | 
  838 |     // Open docked bottom terminal drawer and inspect backend + client logs
  839 |     await page.getByTestId('live-log-toggle').click()
  840 |     const drawer = page.getByTestId('live-terminal-drawer')
  841 |     await expect(drawer).toBeVisible()
  842 |     await expect(drawer.getByText(/Initializing live run: dataset=CIFAR-100-C/)).toBeVisible()
  843 |     await expect(drawer.getByText(/Loading model for bitta_proposal/)).toBeVisible()
  844 |     await expect(drawer.getByText(/Run completed in 0.50s/)).toBeVisible()
  845 |     await expect(drawer.getByText(/Connected: NVIDIA L4/)).toBeVisible()
  846 | 
  847 |     // Copy, Clear, and Close controls work cleanly
  848 |     await drawer.getByRole('button', { name: 'Copy' }).click()
  849 |     await drawer.getByRole('button', { name: 'Clear' }).click()
  850 |     await expect(drawer.getByText(/No pipeline logs yet/)).toBeVisible()
  851 |     await drawer.getByRole('button', { name: 'Close terminal' }).click()
  852 |     await expect(drawer).toBeHidden()
  853 | 
  854 |     // Multi-Run Overview & Per-Domain Breakdown + Export buttons
  855 |     const summary = page.getByTestId('live-results-summary')
  856 |     await expect(summary).toBeVisible()
  857 |     await expect(summary.getByText('CIFAR-100-C (Severity 5)').first()).toBeVisible()
  858 |     await expect(summary.getByText('Gaussian Noise')).toBeVisible()
  859 |     await expect(summary.getByText('Snow')).toBeVisible()
  860 |     await expect(summary.getByRole('button', { name: 'Export Run CSV' })).toBeVisible()
  861 |     await expect(summary.getByRole('button', { name: 'Export Run JSON' })).toBeVisible()
  862 | 
  863 |     expect(consoleErrors).toEqual([])
  864 |     expect(pageErrors).toEqual([])
  865 |   })
  866 | })
  867 | 
```