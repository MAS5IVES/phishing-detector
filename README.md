# Phishing Detector

A phishing-website detector combining machine learning, live HTML inspection, and visual brand-impersonation analysis — delivered as a Flask API with a Chrome extension front-end.

Built as a university project.

---

## Overview

The system scores a URL through three independent components and combines them into a single weighted verdict:

| Component | Weight | What it does |
|---|---|---|
| **URL analysis** | 0.5 | Random Forest classifier over 38 features derived from the URL string alone — no network calls |
| **HTML analysis** | 0.3 | Fetches the live page and scores structural phishing signals (external form actions, hidden iframes, password fields on HTTP, obfuscated JS) |
| **Visual analysis** | 0.2 | Headless-Chrome screenshot, perceptual hash, compared against real brand homepages to catch visual impersonation |

Final score thresholds: **≥60** → Phishing (High), **≥35** → Suspicious (Medium), otherwise Safe (Low).

On top of the model sits a conservative **path-impersonation override** that fires only when three signals co-occur — a brand name in the URL path, two or more phishing-kit keywords, and an embedded domain in the path. When triggered it floors the URL score at 85 rather than forcing 100, keeping the verdict honest about being heuristic.

A hardcoded whitelist of ~35 major and regional domains (including Malaysian/SEA sites such as `maybank2u.com.my`, `shopee.com.my`, `apu.edu.my`) short-circuits analysis entirely for known-good hosts.

---

## Results

Evaluated on a held-out 20% stratified split of the combined dataset (134,212 URLs):

| Metric | Score |
|---|---|
| Accuracy | 97.01% |
| Precision | 90.75% |
| Recall | 92.36% |
| F1 | 91.55% |

Confusion matrix: TN 108,462 · FP 2,215 · FN 1,797 · TP 21,738

### Out-of-distribution performance

The figures above come from a stratified split of the training distribution. A second evaluation uses URLs from outside it — legitimate domains drawn from Tranco ranks 30,001+ (below the top 30,000 added to training) and phishing URLs from PhishTank — scored through the same decision path `/predict` uses. On 500 per class:

| Metric | Value |
|---|---|
| Accuracy | 99.9% (95% CI 99.4–99.98%) |
| Precision | 100% |
| Recall | 99.8% |
| False positives | 0 of 500 legitimate |
| False negatives | 1 of 500 phishing |

### A bypass found by measuring, and closed

Those numbers are what the system scores *after* a fix that this evaluation exposed.

`is_whitelisted()` originally matched on the registrable domain alone, so any URL resolving to a whitelisted entry was returned as Safe with score 0.0 and no analysis — including `docs.google.com/document/d/…`, `sites.google.com/view/…` and `dropbox.com/s/…`. Phishing hosted on legitimate infrastructure is one of the most common patterns in the wild precisely because it inherits the host's reputation.

Running the evaluator against the real decision path made the cost visible: **the whitelist was clearing 48 of 500 PhishTank URLs outright — 48 of the system's 49 total false negatives** — while short-circuiting zero legitimate URLs over the same run, so it was providing no false-positive protection at all.

The rule now clears only a genuinely bare URL: whitelisted registrable domain, subdomain empty or `www`, and no path, query, parameters or fragment. Identical sample, identical model, rule changed:

| | Loose rule | Strict rule |
|---|---|---|
| Accuracy | 95.1% | 99.9% |
| Recall | 90.2% | 99.8% |
| False negatives | 49 | 1 |
| False positives | 0 | 0 |
| Whitelist bypasses | 48 | 0 |

48 true positives recovered at no measurable cost.

### Limits of these numbers

- **The legitimate test URLs are all bare** — `https://www.{domain}`, no path or query — while the phishing URLs are mostly long with deep paths. Features such as `path_length`, `num_path_segments` and `url_length` key directly on that, so part of the 99.9% reflects a test set that is structurally easy to separate rather than detection skill alone. Real browsing is full of legitimate deep URLs, and that is where false positives would be expected to appear. A legitimate set sampled with realistic paths would be a more demanding test and is the clearest next step for this evaluation.
- **Scope.** This measures the URL decision path — whitelist, Random Forest, heuristic floor, 50% threshold. `python model/evaluate.py --mode full` scores the deployed three-component ensemble against a running server, at the cost of needing every target page still live.
- **Prefer the confidence interval** to the point estimate. `evaluate.py` reports a 95% Wilson interval with every accuracy figure; raise `--n` to tighten it.

### On the baseline comparison

The baseline is `phishing_model_cleaned_only.pkl` — same architecture and features, trained on the Kaggle data alone with no Tranco legitimate domains. Regenerate it with `python model/train_cleaned_only.py`, which extracts features live so it always matches the current `features.py`.

On the same 1000 held-out URLs:

| Metric | Baseline | Current | Change |
|---|---|---|---|
| Accuracy | 49.7% | 99.9% | +50.2 |
| Precision | 49.9% | 100% | +50.2 |
| Recall | 99.4% | 99.8% | +0.4 |
| False positives | 500 | 0 | −500 |

**The accuracy row needs reading carefully.** The baseline flagged all 500 legitimate domains — zero true negatives. It had not learned a weak decision boundary; it had collapsed to predicting the positive class, which is why it scores near the 50% a coin flip would give on a balanced set. `evaluate.py` prints an explicit warning when it detects this.

So the contribution of the 30,000 Tranco legitimate domains is **precision, not recall**: recall moved 0.4 points, while false positives went from every legitimate URL to none. That is the finding. A headline framed as a 50-point accuracy gain would overstate it.

Note also that `phishing_model_OLD.pkl` can no longer be scored at all — it requires `num_ampersands` and `subdomain_count`, which the revised `features.py` no longer produces. Any figure previously published from it is a historical artifact; `evaluate.py` skips it with an explanation rather than reporting something uncheckable.

A threshold sweep across 0.05–0.95 confirmed the default 0.50 cutoff is already near-optimal (best F1 0.9319 at 0.50), so it was left unchanged.

**Model**: Random Forest, tuned with `RandomizedSearchCV`, `class_weight='balanced'` to handle the ≈2:1 class imbalance.

---

## Project structure

```
.
├── app.py                      Flask API + live model dashboard
├── demo_dashboard.py           standalone metrics dashboard, port 5001
├── requirements.txt
├── pytest.ini
├── model/
│   ├── features.py             extract_features() — 38 URL features
│   ├── html_analyzer.py        analyze_html() — live page scoring
│   ├── visual_analyzer.py      analyze_visual() — perceptual-hash brand check
│   ├── whitelist.py            shared domain whitelist, used by app and eval
│   ├── brand_hashes.pkl        precomputed hashes of 8 brand homepages
│   ├── preprocess.py           raw dataset cleaning + EDA charts
│   ├── add_legit_data.py       appends Tranco legitimate domains
│   ├── featurize_dataset.py    runs feature extraction over the dataset
│   ├── featurize_tranco.py     same, for Tranco domains
│   ├── train.py                production training path
│   ├── train_from_features.py  trains from pre-featurized CSVs (faster)
│   ├── train_cleaned_only.py   baseline without Tranco data
│   ├── evaluate.py             held-out baseline comparison, --mode full
│   ├── save_metrics.py         writes data/metrics.json
│   ├── confusion_matrix.py     confusion matrix + heatmap
│   ├── threshold_optimization.py
│   ├── overfitting_check.py    train/test gap + 5-fold CV
│   ├── analyze_features.py     importances, FP/FN profiling, correlation
│   └── label_consistency_check.py, check_tranco.py, preprocess_tranco.py
├── extension/                  Chrome extension (Manifest V3)
│   ├── manifest.json
│   ├── background.js           auto-scan + toolbar badge
│   ├── content.js              in-page warning banner
│   ├── popup.html / popup.js / styles.css
│   └── report.html / report.js Reports & History page
├── tests/
│   └── test_phishing_detector.py
├── test_samples/               synthetic phishing pages for manual testing
└── data/                       datasets and generated charts (not in git)
```

---

## Setup

### 1. Install dependencies

```bash
git clone https://github.com/MAS5IVES/phishing-detector.git
cd phishing-detector
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

Visual analysis needs Chrome installed — `webdriver-manager` handles the driver automatically.

### 2. Get the datasets

Datasets are not tracked in git (they total ~250 MB). Download them into `data/`:

| File | Source |
|---|---|
| `malicious_phish.csv` | [Malicious URLs dataset (Kaggle)](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) |
| `tranco_top.csv` | [Tranco list](https://tranco-list.eu/) |
| `verified_online.csv` | [PhishTank](https://phishtank.org/developer_info.php) |

### 3. Build the data pipeline

Run in order from the project root:

```bash
python model/preprocess.py            # → data/cleaned_dataset.csv + EDA charts
python model/add_legit_data.py        # → data/combined_dataset.csv
python model/featurize_dataset.py     # → data/featurized_dataset.csv
python model/featurize_tranco.py      # → data/featurized_tranco.csv
```

### 4. Train the model

```bash
python model/train.py                 # → model/phishing_model.pkl + feature_names.pkl
```

Trained models are not tracked in git (234–500 MB each, over GitHub's 100 MB file limit). Training takes a while — `RandomizedSearchCV` runs 10 candidates with 3-fold CV over ~671k rows.

### 5. Run the server

```bash
python app.py
```

Serves on `http://127.0.0.1:5000`.

There's also a standalone metrics dashboard, independent of `app.py`, that recomputes performance figures live from the trained model:

```bash
python demo_dashboard.py       # http://127.0.0.1:5001
```

### 6. Load the extension

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. **Load unpacked** → select the `extension/` folder

The extension has no functionality without the Flask server running locally.

---

## API

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Health check |
| `/predict` | POST | Body `{"url": "...", "mode": "full"\|"url_only"}`. `url_only` returns the fast ML score; `full` runs all three components and returns the ensemble breakdown |
| `/dashboard` | GET | Model performance dashboard |
| `/dashboard/data` | GET | Recomputes metrics live and returns them as JSON |
| `/static/<filename>` | GET | Serves generated chart PNGs |

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "http://example.com/login", "mode": "url_only"}'
```

---

## Extension features

- **Auto-scan** — badges every tab as you browse: red `!` (≥60%), amber `?` (≥35%), green `✓` (safe). Toggleable.
- **Warning banner** — injected into pages scoring ≥60%, with "Leave this site" and "Dismiss".
- **Manual scan** — scan the current tab or paste a URL; shows a gauge, per-component score bars, and the triggered indicators.
- **History** — last 50 scans in `chrome.storage.local`, exportable as CSV.
- **Reports page** — summary stats plus a formal threat report card for every phishing verdict.

---

## Testing

```bash
pytest                      # unit tests
pytest -m integration       # live tests needing a real browser and network
```

Integration tests are deselected by default via `pytest.ini`.

`test_samples/` holds two hand-crafted synthetic phishing pages (`fake_login.html`, `fake_payment.html`) built to trip nearly every rule in the HTML analyzer. They are synthetic, not captured real-world samples.

---

## Known limitations

- `extract_features()` returns 38 features, but the static `data/dashboard_data.json` reports 35 — a stale manually-curated value. The live `/dashboard/data` route computes it from `len(feature_names)`, so the served dashboard is correct.
- `build_dashboard_data.py` writes a hardcoded snapshot that the Flask route no longer uses; it and `data/dashboard_data.json` are effectively vestigial.
- `html_analyzer.py` fetches with `verify=False`, which is deliberate for inspecting suspicious hosts but means certificate validity is not itself a signal.
- Visual analysis compares against only 8 brand homepages, so impersonation of anything outside that set is invisible to that component.
- The whitelist is hardcoded rather than configurable.

---

## Disclaimer

This is an academic project, not a production security tool. Verdicts are probabilistic and should not be relied on as the sole basis for deciding whether a site is safe.
