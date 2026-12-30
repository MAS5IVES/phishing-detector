"""
Held-out evaluation: baseline model vs current model.

Run from the project root:
    python model/evaluate.py                      # 500 per class, URL path
    python model/evaluate.py --n 2000             # larger sample
    python model/evaluate.py --mode full          # full ensemble, needs app.py running

Two evaluation modes:

  url_only  (default) — reproduces app.py's `mode='url_only'` decision path
              exactly: whitelist short-circuit, then the URL model, then the
              path-impersonation floor, then the 50% threshold. Offline and
              deterministic, so results are reproducible.

  full      — POSTs each URL to a running instance of app.py and uses its
              ensemble verdict (URL + HTML + visual, weighted 0.5/0.3/0.2).
              This measures the deployed system, but needs network access and
              live target pages. Expect many PhishTank URLs to be dead, which
              degrades the HTML and visual components to their failure paths.

Held-out legitimate URLs are drawn from Tranco ranks 30,001+, below the top
30,000 that were added to training, so they are genuinely unseen.
"""

import argparse
import math
import os
import sys

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.append(HERE)

from features import extract_features
from whitelist import is_whitelisted

TRANCO_PATH = os.path.join(ROOT, 'data', 'tranco_top.csv')
PHISHTANK_PATH = os.path.join(ROOT, 'data', 'verified_online.csv')

# These must stay in step with app.py
PHISHING_THRESHOLD = 50.0
HEURISTIC_FLOOR = 85.0
TRANCO_TRAINED_DEPTH = 30000


def wilson_interval(successes, n, z=1.96):
    """95% Wilson score interval. Honest about small samples in a way the
    raw proportion is not."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - spread), min(1.0, centre + spread)


def path_impersonation(features):
    """Same three-signal rule as app.py. Takes the FULL feature dict, not a
    model-specific subset — the old code passed the subset, so for any model
    whose feature_names lacked these three columns the rule silently never
    fired."""
    return (features.get('brand_in_path', 0) >= 1
            and features.get('suspicious_path_keywords', 0) >= 2
            and features.get('embedded_domain_in_path', 0) >= 1)


def build_test_set(n_per_class, seed=42):
    tranco = pd.read_csv(TRANCO_PATH, header=None, names=['rank', 'domain'])
    heldout = tranco.iloc[TRANCO_TRAINED_DEPTH:]
    if len(heldout) < n_per_class:
        sys.exit(f"Only {len(heldout)} held-out Tranco domains available; "
                 f"--n {n_per_class} is too large.")
    legit = heldout.sample(n=n_per_class, random_state=seed)
    legit_urls = [f"https://www.{d}" for d in legit['domain']]

    phish = pd.read_csv(PHISHTANK_PATH)
    if len(phish) < n_per_class:
        sys.exit(f"Only {len(phish)} PhishTank URLs available; "
                 f"--n {n_per_class} is too large.")
    phish_urls = phish.sample(n=n_per_class, random_state=seed)['url'].tolist()

    urls = legit_urls + phish_urls
    labels = [0] * len(legit_urls) + [1] * len(phish_urls)
    return urls, labels


def predict_url_only(url, feats, model, feature_names):
    """Mirrors app.py's url_only branch, whitelist included."""
    if is_whitelisted(url):
        return 0, True
    row = pd.DataFrame([feats])[feature_names]
    prob = float(model.predict_proba(row)[0][1]) * 100
    if path_impersonation(feats):
        prob = max(prob, HEURISTIC_FLOOR)
    return (1 if prob >= PHISHING_THRESHOLD else 0), False


def predict_via_api(url, api_url, suspicious_as):
    import requests
    try:
        r = requests.post(f"{api_url}/predict",
                          json={'url': url, 'mode': 'full'}, timeout=60)
        verdict = r.json().get('prediction', 'Safe')
    except Exception:
        return None
    if verdict == 'Phishing':
        return 1
    if verdict == 'Suspicious':
        return 1 if suspicious_as == 'phishing' else 0
    return 0


def report(label, y_true, y_pred, whitelisted=0, skipped=0):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    lo, hi = wilson_interval(tn + tp, len(y_true))

    print(f"\n{'=' * 58}")
    print(f"  {label}")
    print(f"{'=' * 58}")
    print(f"  Sample size:  {len(y_true)}")
    print(f"  Accuracy:     {acc:.4f}   (95% CI {lo:.4f} – {hi:.4f})")
    print(f"  Precision:    {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  Recall:       {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  F1 Score:     {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"\n  TN {tn:>6}   legit correctly cleared")
    print(f"  FP {fp:>6}   legit flagged as phishing")
    print(f"  FN {fn:>6}   phishing missed")
    print(f"  TP {tp:>6}   phishing caught")
    if whitelisted:
        print(f"\n  {whitelisted} URL(s) short-circuited by the whitelist "
              f"and never reached the model.")
    if skipped:
        print(f"  {skipped} URL(s) unreachable and excluded.")

    # A model that always predicts one class scores at the base rate while
    # being useless. Say so rather than letting accuracy hide it.
    if tn == 0 and fp > 0:
        print("\n  WARNING: zero true negatives — this model flagged every "
              "legitimate URL. It has collapsed to the positive class; its "
              "accuracy figure reflects class balance, not discrimination.")
    if tp == 0 and fn > 0:
        print("\n  WARNING: zero true positives — this model cleared every "
              "phishing URL.")

    return {'label': label, 'accuracy': acc, 'ci': (lo, hi),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'fp': fp, 'fn': fn, 'n': len(y_true)}


def evaluate_model(model_path, names_path, label, urls, labels, feature_rows):
    if not os.path.exists(model_path):
        print(f"\n  Skipping {label}: {os.path.basename(model_path)} not found.")
        return None
    model = joblib.load(model_path)
    feature_names = joblib.load(names_path)

    missing = [c for c in feature_names if c not in feature_rows[0]]
    if missing:
        print(f"\n  Skipping {label}: this model was trained on a feature set "
              f"that no longer exists. extract_features() does not produce "
              f"{missing}. Any figure previously published from this model is "
              f"a historical artifact and is not reproducible against the "
              f"current code.")
        return None

    preds, whitelisted = [], 0
    for url, feats in zip(urls, feature_rows):
        pred, was_white = predict_url_only(url, feats, model, feature_names)
        preds.append(pred)
        whitelisted += was_white
    return report(label, labels, preds, whitelisted=whitelisted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=500,
                    help='URLs per class (default 500)')
    ap.add_argument('--mode', choices=['url_only', 'full'], default='url_only')
    ap.add_argument('--api-url', default='http://127.0.0.1:5000')
    ap.add_argument('--suspicious-as', choices=['phishing', 'safe'],
                    default='phishing',
                    help="full mode: how to score a Suspicious verdict")
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    print(f"Building held-out test set: {args.n} legit + {args.n} phishing...")
    urls, labels = build_test_set(args.n, args.seed)

    if args.mode == 'full':
        print(f"Scoring via the live API at {args.api_url} — this is slow, "
              f"each URL is fetched and screenshotted.")
        preds, kept_labels, skipped = [], [], 0
        for url, lab in zip(urls, labels):
            p = predict_via_api(url, args.api_url, args.suspicious_as)
            if p is None:
                skipped += 1
                continue
            preds.append(p)
            kept_labels.append(lab)
        if not preds:
            sys.exit("No URLs could be scored. Is app.py running?")
        report('Full ensemble (URL + HTML + visual)', kept_labels, preds,
               skipped=skipped)
        return

    print("Extracting features...")
    feature_rows = [extract_features(str(u)) for u in urls]

    print("\n" + "#" * 58)
    print("# BASELINE vs CURRENT — URL decision path, as app.py applies it")
    print("#" * 58)

    # Baseline candidates, best first. phishing_model_cleaned_only.pkl is the
    # reproducible one: Kaggle data only, but trained on the CURRENT feature
    # set, so it isolates the effect of adding Tranco data. phishing_model_OLD
    # predates a feature-set revision and will usually be skipped.
    old = None
    for model_file, names_file, lbl in [
        ('phishing_model_cleaned_only.pkl', 'feature_names_cleaned_only.pkl',
         'Baseline (Kaggle only, current features)'),
        ('phishing_model_OLD.pkl', 'feature_names_OLD.pkl',
         'Baseline (historical, pre-revision features)'),
    ]:
        old = evaluate_model(os.path.join(HERE, model_file),
                             os.path.join(HERE, names_file),
                             lbl, urls, labels, feature_rows)
        if old:
            break

    new = evaluate_model(os.path.join(HERE, 'phishing_model.pkl'),
                         os.path.join(HERE, 'feature_names.pkl'),
                         'Current (Kaggle + Tranco)', urls, labels, feature_rows)

    if old and new:
        print("\n" + "=" * 58)
        print("  SUMMARY")
        print("=" * 58)
        print(f"  Baseline used: {old['label']}")
        print("-" * 58)
        print(f"{'Metric':<18}{'BASELINE':>12}{'CURRENT':>12}{'Change':>14}")
        print("-" * 58)
        for m in ['accuracy', 'precision', 'recall', 'f1']:
            o, n = old[m], new[m]
            print(f"{m.capitalize():<18}{o:>12.4f}{n:>12.4f}{n - o:>+14.4f}")
        print(f"{'False positives':<18}{old['fp']:>12}{new['fp']:>12}"
              f"{new['fp'] - old['fp']:>+14}")
        print(f"{'False negatives':<18}{old['fn']:>12}{new['fn']:>12}"
              f"{new['fn'] - old['fn']:>+14}")
        print(f"\n  Measured on {new['n']} URLs via the URL decision path only. "
              f"Run --mode full to score the deployed ensemble.")


if __name__ == '__main__':
    main()
