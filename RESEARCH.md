# Why Haptilisten is designed this way

This file explains each design decision and the research behind it. The numbers
in the "check" sections come from `backend/haptics.py` and the test suite.

## 1. The three haptic patterns

### The constraint
In a browser, `navigator.vibrate()` can only switch the motor on and off for set
lengths of time. You can't control strength or frequency. So the patterns have
to differ in **rhythm**: how many pulses, how long each is, the gaps between
them, and whether they're even or uneven.

That works in our favour, because rhythm is the vibration parameter people
recognise best:

- Brown, Brewster & Purchase (2005) tested tactile icons ("tactons") that varied
  in rhythm and in vibrotactile roughness. Recognition was **93% for rhythm**
  and 80% for roughness.
- Swerdfeger, Fernquist, Hazelton & MacLean (2009) found that people group
  vibration patterns mainly by rhythm, even when frequency and amplitude also
  vary. Purely rhythmic icons were **easier to learn** than melodic ones.
- Ternes & MacLean (2008) built 84 distinguishable stimuli by varying rhythm.
  Their review cites Chan et al., who found **95% recognition for 7
  metaphor-inspired icons**, with or without extra workload.
- Brown, Brewster & Purchase (2006) found recognition fell to 48% when a third
  parameter was added. Fewer, simpler distinctions work best. We use exactly
  three patterns, each a single rhythm.

### The patterns

| Alert | Name | Pattern (ms on/off) | Feels like | Real-world metaphor |
|---|---|---|---|---|
| Car horn | Staccato | 80/60 ×6 (0.78 s) | Six quick taps | Rapid honking |
| Siren | Wee-woo | 700, 100, 250, 100, 700, 100, 250 (2.2 s) | Long, short, long, short | Two-tone siren wail |
| Alarm | Temporal-3 | 500/500 ×3, then 1.5 s pause (2.5 s) | Three steady beats | The standard fire alarm |

**Horn gets the most urgent pattern.** A horn usually means a vehicle is very
close, right now. Lewis, Eisert & Baldwin (2014) found tactile pulses of 10-150 ms give
the steepest rise in perceived urgency without a matching rise in annoyance,
with diminishing returns at 200 ms and above. Perceived urgency also fell as
the gap between pulses grew. Haas (1992) found the same for sound: shorter gaps
between pulses were rated significantly more urgent. Staccato uses 80 ms pulses
and 60 ms gaps, the shortest in the set.

**Alarm copies the fire-alarm standard.** The evacuation signal in ANSI S3.41,
ISO 8201 and NFPA 72 is "Temporal-3": 0.5 s on, 0.5 s off, three times, then
1.5 s off. OSHA describes the same three-pulse cycle. ISO 8201's introduction
notes that one advantage of a standard temporal pattern is that it can be
applied to visual and tactile signals for people with impaired hearing. Bed
shakers for deaf and hard-of-hearing people already use it, so many users will
know it.

**Siren is the only uneven rhythm.** Its long-short alternation mirrors a
two-tone siren and contrasts with the even pulses of the other two patterns.

### Check: are they actually distinct?
`distinctness_report()` measures each pair two ways.

1. **Feature distance**: log2 differences in pulse count, pulse length,
   evenness, gap length and total length. A distance of 1.0 means a factor-of-2
   difference on one feature.
2. **Envelope similarity**: the best cross-correlation of the two on/off
   timelines, smoothed to about the skin's temporal resolution. 1.0 means
   identical.

| Pair | Feature distance | Envelope similarity |
|---|---|---|
| Horn vs siren | 3.21 | 0.23 |
| Horn vs alarm | 4.03 | 0.33 |
| Siren vs alarm | 2.15 | 0.29 |

The three patterns also differ on every single feature at once: pulse count
(6, 4, 3), pulse length (80 ms, 250-700 ms, 500 ms) and evenness (even,
uneven, even). The tests require a feature distance above 1.5 and a similarity
below 0.5 for every pair. Each pattern is also checked against typical phone
vibrations (notification buzzes and the incoming-call pattern). The closest
match is **alarm vs. incoming call** (distance 1.69), because both are even
pulses; the alarm's pulses are half as long and it plays three, not a
continuous ring. Every pulse and gap is at least 50 ms, so phone motors have
time to spin up and stop.

### Check: can *people* tell them apart?
The numbers above are a design check, not proof. The only real proof is people
recognising the patterns. So the app has a **Learn** screen (feel each pattern)
and a **Test yourself** quiz: 12 rounds of absolute identification, the same
method Brown et al. used. The Python server scores each test
(`score_quiz` in `backend/haptics.py`), saves the result to
`data/quiz_results.jsonl`, and reports accuracy, a confusion matrix and which
pair you mix up most. The target is **90%**, just under the 93% Brown et al.
measured for rhythm alone.

To validate properly, ask several people (ideally deaf or hard-of-hearing
users) to spend about 5 minutes in Learn, then take the test twice: phone in
hand, then phone in a pocket. Pool their `quiz_results.jsonl` lines. If one
pair falls below 90%, change that pattern in `TACTONS`. The tests will tell
you if your change makes the set less distinct.

## 2. The interface

- **Visual and vibration together.** Goodman et al. (CHI 2020) studied
  smartwatch sound feedback with 16 deaf and hard-of-hearing (DHH)
  participants. Their findings confirmed that combining visual and haptic
  feedback matters. Every alert therefore vibrates, flashes a full-screen card
  in the category's colour with a large icon and name, and animates the
  pattern strip in time with the motor. Colour is never the only cue.
- **Filtering.** In the same study, real-world use led participants to ask for
  sound filtering, partly to limit haptic feedback. Each category has its own
  on/off switch, and reminders for a continuing sound are limited (8 s by
  default, adjustable or off).
- **What people want to hear.** Findlater et al. (CHI 2019) surveyed 201 DHH
  people and found urgent alerts among the highest-priority sounds. Several
  studies report a strong desire for safety sounds such as alarms and sirens.
  That's why these three categories come first.
- **Identity and loudness.** Goodman et al. explored how to show sound
  identity, loudness and direction. Each alert shows the specific type (e.g.
  "Ambulance siren") and whether it is getting louder. Getting louder can mean
  the vehicle is getting closer. A loud sound plays the pattern twice; the
  rhythm stays the same, so it's still recognisable.
- **History.** A log of recent alerts, so a missed buzz can be checked later.
- **Road-sign visual language.** Sign yellow for horns, emergency blue for
  sirens, fire red for alarms, on an asphalt-grey background. The typeface is
  Overpass, an open font based on US highway-sign lettering. All text meets
  WCAG AA contrast (6.3:1 or better on alert screens).

## 3. The sound model

- **YAMNet** (Google, Apache 2.0) is a MobileNetV1 network pretrained on
  AudioSet's 521 sound classes. Those classes include car horns, police,
  ambulance and fire-engine sirens, smoke alarms, fire alarms and car alarms.
  It takes 16 kHz mono audio and produces scores every 0.48 s. It's small
  enough to run in real time on a laptop CPU.
- **Zero-shot mode** uses YAMNet's own AudioSet scores, so the app works before
  you train anything.
- **Trained mode** follows Google's transfer-learning approach: YAMNet's
  1024-number embeddings go into a small classifier trained on your data
  (horn / siren / alarm / background). The training script compares logistic
  regression with a small neural network and keeps whichever scores best on
  the validation split.
- **Evaluation without leakage.** Splits use each dataset's official folds, so
  pieces of one recording never appear in both training and test.
- **Robustness.** Training clips are mixed with street noise at 0-15 dB SNR,
  made quieter, and sometimes muffled, to imitate a busy street and a phone in
  a pocket. Silent frames inside alert clips are dropped so silence isn't
  learned as "siren".
- **Fewer false alarms.** Each category's threshold is the lowest one that
  keeps precision at or above 90% on validation. An alert also needs 2 of 3
  windows (about 1.5 s) to agree. Horns are the exception: they can be a single
  short honk, so one very confident window is enough.
- **No noise suppression.** The browser's speech processing (noise
  suppression, echo cancellation, auto gain) is switched off, because noise
  suppression is designed to remove exactly the sounds we want to hear.
- SoundWatch (Jain et al., ASSETS 2020) used the same overall design:
  pretrained low-resource CNNs classifying sounds for DHH users in real time.

## 4. Known limits

- **iPhone can't vibrate from a web page.** Safari on iOS, and every iOS
  browser, doesn't implement the Vibration API. Firefox has also removed it.
  Vibration works in Chrome (and other Chromium browsers) on Android. On iPhone
  the app gives visual alerts only; a native app or an Apple Watch app would
  be needed for haptics.
- **The page must stay open.** Mobile browsers pause pages in the background.
  The app keeps the screen awake while listening.
- **Phone motors vary.** Cheap motors smear short pulses. If the horn pattern
  feels like one long buzz on a phone, lengthen its pulses and gaps to
  100/80 ms.
- **The patterns haven't been validated with users yet.** Use the quiz,
  ideally with DHH participants, before relying on them.
- **This is an assistive aid, not a safety device.** Don't rely on it as your
  only warning.

## References

- Brown, L. M., Brewster, S. A., & Purchase, H. C. (2005). A first investigation into the effectiveness of Tactons. *World Haptics 2005.* https://core.ac.uk/download/1393758.pdf
- Brown, L. M., Brewster, S. A., & Purchase, H. C. (2006). Multidimensional Tactons for non-visual information presentation in mobile devices. *MobileHCI 2006.* https://core.ac.uk/download/1393792.pdf
- Swerdfeger, B. A., Fernquist, J., Hazelton, T. W., & MacLean, K. E. (2009). Exploring melodic variance in rhythmic haptic stimulus design. *Graphics Interface 2009.* https://www.cs.ubc.ca/labs/spin/sites/default/files/local_pdfs/swerdfeger2009gi_0.pdf
- Ternes, D., & MacLean, K. E. (2008). Designing large sets of haptic icons with rhythm. *EuroHaptics 2008.* https://www.cs.ubc.ca/labs/spin/sites/default/files/local_pdfs/ternes2008eh_0.pdf
- Lewis, B. A., Eisert, J. L., & Baldwin, C. L. (2014). Effect of tactile location, pulse duration, and interpulse interval on perceived urgency. *Transportation Research Record 2423.* https://journals.sagepub.com/doi/full/10.3141/2423-02
- Haas, E. C. (1992). A pilot study on the perceived urgency of multitone and frequency-modulated warning signals. *Proc. Human Factors Society 36.*
- ISO 8201: Audible emergency evacuation signal. https://webstore.ansi.org/preview-pages/ISO/preview_ISO+8201-2017.pdf
- OSHA, Employee alarm systems (temporal-three pattern). https://www.osha.gov/etools/evacuation-plans-procedures/emergency-standards/employee-alarms/
- Goodman, S., et al. (2020). Evaluating smartwatch-based sound feedback for deaf and hard-of-hearing users across contexts. *CHI 2020.* https://par.nsf.gov/servlets/purl/10172669
- Findlater, L., et al. (2019). Deaf and hard-of-hearing individuals' preferences for wearable and mobile sound awareness technologies. *CHI 2019.* https://par.nsf.gov/servlets/purl/10106042
- Jain, D., et al. (2020). SoundWatch: Exploring smartwatch-based deep learning approaches to support sound awareness for deaf and hard of hearing users. *ASSETS 2020.* https://par.nsf.gov/servlets/purl/10265879
- Dim, C. A., Sampaio Neto, N. C., & de Morais, J. M. (2024). HornBase - A Car Horns Dataset (Version 2). Mendeley Data. doi:10.17632/y5stjsnp8s.2 (CC BY 4.0)
- TensorFlow: Transfer learning with YAMNet for environmental sound classification. https://www.tensorflow.org/tutorials/audio/transfer_learning_audio
- W3C Vibration API implementation report (browser support). https://w3c.github.io/vibration/reports/implementation.html
