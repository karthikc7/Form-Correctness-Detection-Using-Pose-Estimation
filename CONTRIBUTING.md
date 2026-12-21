# Contributing

Start with the [setup guide](README.md#run-the-sample). Create a branch from main and keep each pull request focused on one change.

## Report an incorrect count

[Open an issue](https://github.com/karthikc7/Form-Correctness-Detection-Using-Pose-Estimation/issues/new) with your OS, Python version, input frame rate, affected arm, timestamp, expected count and actual count. Include a minimal synthetic keypoint sequence or a few anonymized CSV rows. Only share footage you have permission to publish.

## Test a change

Run `python -m unittest discover -s tests -v`. For a counting bug, include a regression test with a sequence that failed before the fix. For overlay changes, run the sample and compare the video and CSV at the same timestamp. Keep local outputs in `runs/` and avoid committing generated media or caches.

Describe the observed problem, your fix, test results and any limitations in the pull request. Contributions must be compatible with [AGPL-3.0-only](LICENSE).

Useful first contributions include testing a temporary loss of one arm during a curl and measuring how camera angle affects the count.
