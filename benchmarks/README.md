# Benchmark against go-alert-detector

`go_alert_baseline/` wraps the rule-based detector from
https://github.com/therealPaulPlay/go-alert-detector in a tiny command-line
program, so `training/benchmark.py` can score it on exactly the same audio as
Haptilisten.

## Build it (once)

You need Go 1.24 or newer (https://go.dev/dl/).

```bash
# from the haptilisten folder
# the go-alert-detector zip should already be unzipped into datasets/goalert_github/
cd benchmarks/go_alert_baseline
go mod tidy
go build -o go_alert_baseline .        # Windows: go build -o go_alert_baseline.exe .
cd ../..
```

`go.mod` expects the repo at `datasets/goalert_github/go-alert-detector-main`
(where unzipping `go-alert-detector-main.zip` into `datasets/goalert_github`
puts it). If yours is elsewhere, change the `replace` line.

## Run it

```bash
python -m training.benchmark
```

It finds the datasets in their `datasets/` folders and the compiled baseline
here automatically. Add `--no-model` to score only the rule-based detector.

## Baseline numbers

Measured on the repo's 223 labelled clips (2 ambiguous timer sounds left out),
with audio resampled to 16 kHz as Haptilisten hears it:

| Condition | Recall | False alarms |
|---|---|---|
| Whole file (its own test) | 95.9% | 0.8% |
| Must alert within 2 s | 48.0% | 9.6% |
| Must alert within 4 s | 66.3% | 7.2% |
| Must alert within 8 s | 93.9% | 2.4% |
| Alerts mixed with noise at 10 dB SNR (8 s) | 81.6% | n/a |
| … at 5 dB SNR | 65.3% | n/a |
| … at 0 dB SNR | 29.6% | n/a |
| sirens_kaggle, 593 clips of 3 s (never seen by the rules) | 66.9% | 19.5% |

The rules were tuned on the go-alert files, so the whole-file row is a best
case. The sirens_kaggle row shows how they do on recordings they've never heard. Haptilisten alerts after about 1.5 s, so the 2 s and 4 s rows and the
noise rows are the ones that matter for the app.
