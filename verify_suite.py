"""Verify discovery and report an explicit pass count in GitHub Actions."""
import os
import unittest
from pathlib import Path


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover('.')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = (result.wasSuccessful() and result.testsRun == 66
              and not result.skipped and not result.expectedFailures)
    summary = (f'{result.testsRun} tests, {len(result.failures)} failures, '
               f'{len(result.errors)} errors, {len(result.skipped)} skipped')
    print(summary)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8') as f:
            print('### Offline verification', summary, sep='\n\n', file=f)
    if not passed:
        raise SystemExit('Expected 66 successful tests without skips or expected failures.')
