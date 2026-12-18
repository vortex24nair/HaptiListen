<p align="center">
  <img src="docs/images/hero.png" alt="Haptilisten: a phone app that recognises car horns, sirens and alarms and turns each into its own vibration pattern" width="100%">
</p>

<p align="center">
  <b>Feel the sounds that matter.</b><br>
  An open-source sound-awareness app for Deaf and hard-of-hearing people. An AI sound model running in Python
  recognises <b>car horns</b>, <b>sirens</b> and <b>alarms</b>, and your phone answers with a vibration rhythm
  you can tell apart without looking, plus a full-screen visual alert.
</p>

<p align="center">
  <img alt="Python 3.10-3.13" src="https://img.shields.io/badge/python-3.10--3.13-1e2125?logo=python&logoColor=ffc20e">
  <img alt="TensorFlow YAMNet" src="https://img.shields.io/badge/model-YAMNet%20%2B%20trained%20head-1e2125?logo=tensorflow&logoColor=ffc20e">
  <img alt="FastAPI" src="https://img.shields.io/badge/server-FastAPI-1e2125?logo=fastapi&logoColor=3d86ff">
  <img alt="Licence MIT" src="https://img.shields.io/badge/code-MIT-1e2125">
</p>

> **Live demo:** coming soon. Until then, [run it yourself](#run-it) in about 10 minutes; the trained model is included in this repo.

---

## Why this matters

Hearing people get warnings for free. A horn from behind, a siren coming up the street, a smoke alarm in the next room: these sounds exist to grab attention **right now**, and they only work if you can hear them.

- Over **430 million people** worldwide need rehabilitation for disabling hearing loss, and the World Health Organization expects that to pass **700 million by 2050** ([WHO](https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss)).
- Homes can have strobe lights and bed shakers for smoke alarms, but there's nothing like that for a car horn at a crosswalk or an ambulance approaching on a bike ride.
- In research with Deaf and hard-of-hearing people, safety sounds such as alarms and sirens rank among the sounds they most want to know about ([Findlater et al., CHI 2019](https://par.nsf.gov/servlets/purl/10106042)). Participants valued **visual and vibration feedback together** and asked for control over which sounds alert them ([Goodman et al., CHI 2020](https://par.nsf.gov/servlets/purl/10172669)).

A plain buzz isn't enough: "something is loud" doesn't tell you whether to step back onto the curb, pull over, or leave the building. Haptilisten gives each kind of danger **its own rhythm**, so you know what it is from the vibration alone.

<p align="center">
  <img src="docs/images/screens.png" alt="Five app screens: the Listen screen, full-screen alerts for a car horn, a siren and an alarm, and the Learn screen" width="100%">
</p>

## What it does

- **Listens through your phone's microphone** and recognises three kinds of alert: car horns, sirens (police, ambulance, fire engine) and alarms (smoke, fire, car, alarm clock).
- **Vibrates in a distinct rhythm** for each one, and flashes a full-screen card in the alert's colour with a large icon. Colour is never the only cue.
- **Shows extra detail:** the specific type ("Ambulance siren") and whether the sound is **getting louder**, which can mean it's getting closer.
- **Lets you filter:** turn each alert type on or off, set sensitivity, and limit repeat reminders.
- **Teaches you the patterns:** a Learn screen to feel each rhythm, and a 12-round recognition test, scored by the server.
- **Keeps a history** of recent alerts, so you can check a buzz you missed.
- **Learns from your own sounds:** record your smoke alarm or your street in the app, and they're saved as training data.

## The three vibration patterns

<p align="center">
  <img src="docs/images/haptic_patterns.png" alt="Diagram of the three vibration patterns drawn to scale: car horn is six quick taps, siren is long-short-long-short, alarm is three steady half-second beats" width="100%">
</p>

A web page can only switch the phone's motor on and off, so the patterns differ by **rhythm**, which is the vibration feature people recognise best. In one study, people identified vibration patterns by rhythm **93%** of the time ([Brown, Brewster & Purchase, 2005](https://core.ac.uk/download/1393758.pdf)).

| Alert | Pattern | Why this rhythm |
|---|---|---|
| **Car horn** | *Staccato*: six 80 ms taps (0.78 s) | Short pulses with short gaps feel the most urgent ([Lewis, Eisert & Baldwin, 2014](https://journals.sagepub.com/doi/full/10.3141/2423-02)). A horn means a vehicle is close, right now. |
| **Siren** | *Wee-woo*: long, short, long, short (2.2 s) | Follows the two-tone siren wail, and is the only uneven rhythm of the three. |
| **Alarm** | *Temporal-3*: three 0.5 s beats, 1.5 s pause | The international fire-evacuation pattern (ISO 8201 / NFPA 72), already used by bed shakers for Deaf people. |

The three differ on every feature at once: pulse count (6 / 4 / 3), pulse length, and evenness. `backend/haptics.py` checks this mathematically; the in-app test checks it with people. Full reasoning and sources are in [RESEARCH.md](RESEARCH.md).

## How it works

```mermaid
flowchart LR
    A["📱 Phone browser<br/>microphone"] -- "audio stream<br/>(WebSocket)" --> B["🐍 Python server<br/>FastAPI"]
    B --> C["YAMNet<br/>pretrained on AudioSet<br/>1,024-number embedding"]
    C --> D["Trained classifier<br/>horn / siren / alarm /<br/>background"]
    D --> E["Alert logic<br/>2-of-3 votes · cooldown ·<br/>filters · loudness trend"]
    E --> F["Haptic patterns<br/>(haptics.py)"]
    F -- "alert + pattern" --> A
```

All the logic is in Python. The browser only captures audio, shows results, and plays the vibration pattern the server sends back.

1. **Audio in:** the browser streams raw microphone audio. Speech processing is switched off, because noise suppression is designed to remove exactly these sounds.
2. **YAMNet:** Google's open-source sound model, trained on over 2 million YouTube clips across 521 sound classes. It turns each second of audio into 1,024 numbers that describe the sound.
3. **Trained classifier:** a small network trained on the datasets below decides between horn, siren, alarm and background.
4. **Alert logic:** to avoid false alarms, a sound must be detected in 2 of the last 3 half-second windows. A single very confident window is enough for a horn, because honks can be short.
5. **Haptics:** the server picks the pattern and sends it to the phone. A very loud sound plays the pattern twice; the rhythm stays the same, so it's still recognisable.

## Results

Trained on 3,894 clips from four public datasets and tested on **736 clips the model never saw during training**. Each test clip comes from recordings kept separate from the training data (see [Datasets](#datasets)).

| Metric (test set) | Score |
|---|---|
| **Accuracy** | **88.7%** |
| Macro precision | 0.821 |
| Macro recall | 0.917 |
| **Macro F1** | **0.860** |
| Weighted F1 | 0.893 |

### Per class

| Class | Precision | Recall | F1 | Avg. precision | Test clips |
|---|---|---|---|---|---|
| Car horn | 0.63 | 0.87 | 0.73 | 0.80 | 116 |
| Siren | 0.95 | **0.99** | **0.97** | 0.99 | 73 |
| Alarm | 0.74 | 0.93 | 0.82 | 0.93 | 15 |
| Background | 0.97 | 0.88 | 0.92 | 0.98 | 532 |

Sirens are almost perfect: 72 of 73 caught. Horns are caught 87% of the time, but some background clips get mistaken for horns (59 of 532), so **reducing false horn alerts is the main thing to improve**. The alarm test set is small (15 clips), so treat its numbers as a rough guide.

<p align="center">
  <img src="docs/images/results/confusion_matrix.png" alt="Confusion matrix of test clip counts" width="49%">
  <img src="docs/images/results/confusion_matrix_normalized.png" alt="Confusion matrix as percentage of each true class" width="49%">
</p>

### Model comparison

Three classifiers were trained on the same YAMNet embeddings. The best one was **chosen on the validation set**; test scores are shown for reference and played no part in the choice.

| Model | Val F1 | Test accuracy | Test precision | Test recall | Test F1 | Trained parameters | Size | Train time |
|---|---|---|---|---|---|---|---|---|
| Logistic regression (C=0.1) | 0.792 | 83.8% | 0.721 | 0.911 | 0.776 | 4,100 | 41.5 KB | 3.5 s |
| Logistic regression (C=1) | 0.785 | 84.7% | 0.725 | 0.914 | 0.783 | 4,100 | 41.5 KB | 5.9 s |
| **Neural network, 256 units (chosen)** | **0.822** | **88.7%** | **0.821** | **0.917** | **0.860** | 263,428 | 3.0 MB | 10.8 s |

On top of these, YAMNet itself has about 3.7 million parameters and is shared by all three. Training takes seconds because only the small classifier is trained; YAMNet stays frozen.

### Curves

<p align="center">
  <img src="docs/images/results/precision_recall_curves.png" alt="Precision-recall curves per class" width="49%">
  <img src="docs/images/results/training_curve.png" alt="Neural network training loss and validation accuracy per epoch" width="49%">
</p>
<p align="center">
  <img src="docs/images/results/threshold_curves.png" alt="Precision, recall and F1 versus alert threshold for horn, siren and alarm" width="100%">
</p>
<p align="center">
  <img src="docs/images/results/learning_curves.png" alt="Learning curves: accuracy, precision and F1 versus number of training clips" width="100%">
</p>

**What the curves say:**
- **Threshold curves:** the dashed line is the threshold the app uses for each alert, picked on the validation set to keep false alarms rare. Sirens stay above 0.95 F1 for any threshold from 0.5 to 0.8. Horns trade precision for recall more steeply.
- **Learning curves:** validation scores mostly level off after about 600 training clips, while training scores sit near 1.0. More of the same data won't help much; **more varied** horn and background recordings will.

### Compared with a rule-based detector

[go-alert-detector](https://github.com/therealPaulPlay/go-alert-detector) is an open-source rule-based siren and alarm detector. Its numbers below were measured with this repo's benchmark, which scores it the way a phone app is used:

| Condition | Rule-based detector |
|---|---|
| Whole recording (its own test files) | 95.9% caught, 0.8% false alarms |
| Must alert within 2 s | 48.0% caught, 9.6% false alarms |
| Must alert within 4 s | 66.3% caught, 7.2% false alarms |
| Alert as loud as background noise (0 dB SNR) | 29.6% caught |
| New siren recordings it wasn't tuned on (3 s clips) | 66.9% caught, 19.5% false alarms on traffic |

The rules need about 8 seconds of audio and struggle in noise. Haptilisten decides after about 1.5 seconds. A full head-to-head run on held-out clips can be produced with `python -m training.benchmark` (see [benchmarks/README.md](benchmarks/README.md)).

## Datasets

Four public datasets were used. Each lives in its own folder under `datasets/`, named after its source, and the same name tags every clip in the training manifest, so any clip can be traced back. **No audio is included in this repo**; each folder's `SOURCE.md` says how to download it.

| Folder | Dataset | Clips used (horn / siren / alarm / background) | Licence |
|---|---|---|---|
| `esc50_github` | [ESC-50](https://github.com/karolpiczak/ESC-50): 2,000 five-second environmental sound clips, 50 classes | 40 / 40 / 40 / 1,880 | CC BY-NC (non-commercial) |
| `hornbase_mendeley` | [HornBase - A Car Horns Dataset](https://data.mendeley.com/datasets/y5stjsnp8s/2): 1-second clips recorded by phones inside a car | 538 / 0 / 0 / 540 | CC BY 4.0 |
| `sirens_kaggle` | [Emergency Vehicle Siren Sounds](https://www.kaggle.com/datasets/vishnu0399/emergency-vehicle-siren-sounds): 3-second ambulance, fire-truck and traffic clips | 0 / 393 / 0 / 200 | Free to use, modify and redistribute (author's statement) |
| `goalert_github` | Test audio from [go-alert-detector](https://github.com/therealPaulPlay/go-alert-detector): sirens, alarms and tricky non-alerts from many countries | 1 / 39 / 58 / 125 | Code MIT; audio not licensed for redistribution |
| **Total** | | **579 / 472 / 98 / 2,745** | |

How the data is kept honest:
- **No leaks between training and test.** ESC-50 uses its official folds. HornBase is split by recording scenario, because one honk appears in several overlapping files and on two phones. The Kaggle sirens are split by file number, because neighbouring clips are slices of the same video.
- **Cleaned automatically:** 6 exact duplicates and 3 near-silent "siren" clips are removed.
- **Ready for real streets:** training clips are mixed with street noise at 0-15 dB signal-to-noise ratio, made quieter, and sometimes muffled, to imitate a phone in a pocket.
- **Relabelled with care:** the go-alert audio only had "alert / no alert" labels. Each file was mapped to horn / siren / alarm / background in [`training/goalert_github_labels.csv`](training/goalert_github_labels.csv).

Because ESC-50 is non-commercial, this trained model is for non-commercial use. A commercial version would need retraining without it.

## Run it

You need **Python 3.10-3.13** and about 3 GB of free disk space for TensorFlow. The trained model (`models/head.joblib`) is included, so you can run the app without training anything.

### 1. Get the code and set up

<details open>
<summary><b>macOS</b></summary>

```bash
git clone https://github.com/YOUR-USERNAME/haptilisten.git
cd haptilisten
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
</details>

<details>
<summary><b>Windows</b> (PowerShell)</summary>

```powershell
git clone https://github.com/YOUR-USERNAME/haptilisten.git
cd haptilisten
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
</details>

<details>
<summary><b>Linux</b></summary>

```bash
git clone https://github.com/YOUR-USERNAME/haptilisten.git
cd haptilisten
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
</details>

Check everything works: `python -m pytest -q` should print **48 passed**.

### 2. Start the app

```bash
python -m backend.server
```

Open **http://localhost:8000** and tap **Start listening**. The first start downloads YAMNet (about 15 MB). **Settings → Model** should say "Using your trained model".

### 3. Use it on your phone

Browsers only allow the microphone on secure (`https://`) pages, so start the server with:

```bash
python -m backend.server --https
```

It prints an address like `https://192.168.1.23:8000`. Open it on your phone, on the same Wi-Fi. Your browser will warn about the certificate because the server made it itself: choose **Advanced → Proceed**.

> **Vibration works in Chrome on Android.** iPhones (in any browser) and Firefox can't vibrate from a web page, so they get the visual alerts only. Keep the screen on and the page open: phones stop vibrating for pages in the background.

| Command | What it does |
|---|---|
| `python -m backend.server` | Run on this computer (http://localhost:8000) |
| `python -m backend.server --https` | Run for phones on your Wi-Fi |
| `python -m backend.server --port 9000` | Use another port |
| `python -m backend.server --demo` | Try the interface without TensorFlow (detects nothing) |

## Train your own model

Training only teaches the small classifier on top of YAMNet, so it runs on an ordinary laptop CPU; no GPU needed.

1. **Download the datasets** into their folders. Each `datasets/<source>/SOURCE.md` has the link; unzip each download into its folder as-is.
2. **Optional but recommended: record your own sounds.** In the app, go to **Settings → Teach the model**: your smoke alarm's test button, horns and sirens on your street, and everyday background sounds. They're saved to `data/custom/<label>/`.
3. **Run the pipeline:**

```bash
python -m training.prepare_datasets              # build the clip list (finds datasets automatically)
python -m training.extract_embeddings --augment 3  # run clips through YAMNet (the slow step, ~15-60 min)
python -m training.train                         # train, test, save the model and charts
```

`train` saves the model to `models/head.joblib`, and a full report to `results/run_<date>_<time>/`: confusion matrices, precision/recall/F1 curves, learning curves, a model comparison table and per-class metrics. Restart the server to use the new model.

| Command | What it does |
|---|---|
| `python -m training.prepare_datasets --only esc50_github hornbase_mendeley` | Use only some datasets |
| `python -m training.train --no-learning-curve` | Train faster, without the learning curves |
| `python -m training.evaluate my_recording.wav --verbose` | See when alerts would fire on your own recording |
| `python -m training.benchmark` | Compare with the rule-based detector (needs Go; see [benchmarks/README.md](benchmarks/README.md)) |

### Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` (already in `requirements.txt`) |
| `CERTIFICATE_VERIFY_FAILED` on macOS | Handled automatically via `certifi`. If it persists, run `/Applications/Python 3.13/Install Certificates.command` |
| "Microphone needs a secure page" | Use `--https`, or open the app on `localhost` |
| A dataset shows as "not found" | It's not in its `datasets/<source>/` folder; check that folder's `SOURCE.md` |
| No vibration | Use Chrome on Android with the screen on; check **Settings → Vibrate** |

## Project structure

```
backend/      Python server: model, alert logic, haptic patterns, API
frontend/     web app: HTML, CSS, JavaScript, audio capture
training/     dataset prep, YAMNet embeddings, training, evaluation, benchmark
models/       the trained classifier (head.joblib) and its report
datasets/     one folder per source; audio not included (see SOURCES.md)
benchmarks/   Go wrapper for the rule-based baseline
docs/images/  pictures for this README
tests/        48 tests (no TensorFlow or datasets needed)
RESEARCH.md   the design reasoning, with sources
```

## Roadmap

Horns, sirens and alarms come first because they're about safety. The goal is to cover the sounds that make everyday life work:

- **More sound types:** doorbells, knocking, dogs barking, a baby crying, a kettle or microwave finishing, glass breaking, someone calling your name. YAMNet already knows most of these sounds, so each one mainly needs labelled examples.
- **Patterns that scale:** people can reliably learn only a handful of vibration patterns, so new sounds would be grouped into families (safety, home, people), each with its own rhythm, with the screen showing the exact sound.
- **Fewer false horn alerts:** more varied horn and street recordings, and hard examples like engines and brakes.
- **Smartwatch alerts:** a vibration on the wrist is harder to miss than a phone in a pocket (Wear OS first, then Apple Watch).
- **A native iPhone app:** Core Haptics can control vibration strength and texture, not only on/off, so iPhone users get vibration alerts too.
- **On-device processing:** run the model on the phone (TensorFlow Lite or Core ML), so it works offline and no audio ever leaves the device.
- **Direction:** use multiple microphones to tell you *where* a sound is coming from.
- **Studies with Deaf and hard-of-hearing users:** the patterns are designed from research, but they still need to be tested with the people they're for. The in-app test is built to collect exactly that data.
- **Personal sounds:** let each user teach the app their own doorbell, alarm or pet in a few taps.

## Limitations

- **Haptilisten is an assistive aid, not a certified safety device.** Don't rely on it as your only warning.
- Vibration only works in Chrome on Android, with the screen on and the page open.
- Alarm results are based on a small test set (15 clips); more alarm recordings are needed.
- The vibration patterns haven't yet been tested in a formal study with Deaf and hard-of-hearing users.
- Audio is processed by the Python server you run. Nothing is stored unless you choose to record training clips.

## References

**Datasets**
- Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. *Proceedings of the 23rd ACM International Conference on Multimedia.* https://github.com/karolpiczak/ESC-50
- Dim, C. A., Sampaio Neto, N. C., & de Morais, J. M. (2024). *HornBase - A Car Horns Dataset* (Version 2). Mendeley Data. https://doi.org/10.17632/y5stjsnp8s.2
- vishnu0399. *Emergency Vehicle Siren Sounds.* Kaggle. https://www.kaggle.com/datasets/vishnu0399/emergency-vehicle-siren-sounds
- therealPaulPlay. *go-alert-detector* (test audio and rule-based baseline). https://github.com/therealPaulPlay/go-alert-detector

**Model**
- YAMNet, Google, Apache 2.0. https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
- TensorFlow: Transfer learning with YAMNet for environmental sound classification. https://www.tensorflow.org/tutorials/audio/transfer_learning_audio

**Haptics and accessibility research**
- Brown, L. M., Brewster, S. A., & Purchase, H. C. (2005). A first investigation into the effectiveness of Tactons. *World Haptics.* https://core.ac.uk/download/1393758.pdf
- Lewis, B. A., Eisert, J. L., & Baldwin, C. L. (2014). Effect of tactile location, pulse duration, and interpulse interval on perceived urgency. *Transportation Research Record 2423.* https://journals.sagepub.com/doi/full/10.3141/2423-02
- ISO 8201: Audible emergency evacuation signal; OSHA, [Employee alarm systems](https://www.osha.gov/etools/evacuation-plans-procedures/emergency-standards/employee-alarms/).
- Findlater, L., et al. (2019). Deaf and hard-of-hearing individuals' preferences for wearable and mobile sound awareness technologies. *CHI 2019.* https://par.nsf.gov/servlets/purl/10106042
- Goodman, S., et al. (2020). Evaluating smartwatch-based sound feedback for deaf and hard-of-hearing users across contexts. *CHI 2020.* https://par.nsf.gov/servlets/purl/10172669
- Jain, D., et al. (2020). SoundWatch: Exploring smartwatch-based deep learning approaches to support sound awareness for deaf and hard of hearing users. *ASSETS 2020.* https://par.nsf.gov/servlets/purl/10265879
- World Health Organization. *Deafness and hearing loss* (fact sheet). https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss

More sources, and the full reasoning behind every design choice, are in [RESEARCH.md](RESEARCH.md).

## Licence

The code is released under the [MIT Licence](LICENSE). The datasets keep their own licences (see [Datasets](#datasets)); none of their audio is included here. Because ESC-50 is licensed for non-commercial use only, the trained model in `models/` is for non-commercial use.
