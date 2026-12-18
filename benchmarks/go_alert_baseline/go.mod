module haptilisten/go_alert_baseline

go 1.24

require github.com/therealPaulPlay/go-alert-detector v0.0.0

// Point this at your copy of the repo (see benchmarks/README.md).
replace github.com/therealPaulPlay/go-alert-detector => ../../datasets/goalert_github/go-alert-detector-main
