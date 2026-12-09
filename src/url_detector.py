"""ML + lexical URL phishing classifier trained on dataset_manifest.csv URLs."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.metrics import compute_classification_metrics, file_size_mb

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "dataset_manifest.csv"
URL_MODEL_PATH = ROOT / "outputs" / "checkpoints" / "url_detector.joblib"
URL_METRICS_PATH = ROOT / "outputs" / "results" / "url_benchmark.json"

SUSPICIOUS_TLDS = {
    "cc", "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "icu",
    "vip", "work", "click", "link", "cam", "rest", "zip", "mov", "buzz",
}
PHISH_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "update", "secure", "account",
    "bank", "paypal", "okta", "microsoft", "apple", "wallet", "crypto",
    "captcha", "confirm", "unlock", "billing", "invoice", "auth",
)
IP_REGEX = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def normalize_url_input(raw_url: str) -> str:
    """Ensure URL has a scheme so urlparse extracts hostname cleanly."""
    text = raw_url.strip()
    if not text:
        raise ValueError("URL cannot be empty.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        text = "http://" + text
    parsed = urlparse(text)
    if not parsed.netloc:
        raise ValueError("Invalid URL: missing hostname.")
    return text


def extract_lexical_features(url: str) -> Tuple[List[float], List[dict], dict]:
    """Compute numeric lexical features and human-readable risk signals for one URL."""
    norm = normalize_url_input(url)
    parsed = urlparse(norm)
    host = (parsed.hostname or "").lower()
    path_query = (parsed.path or "") + ("?" + parsed.query if parsed.query else "")
    lower_full = norm.lower()

    host_parts = [p for p in host.split(".") if p]
    tld = host_parts[-1] if host_parts else ""
    subdomain_count = max(0, len(host_parts) - 2)
    is_ip = 1.0 if IP_REGEX.match(host) else 0.0
    is_https = 1.0 if parsed.scheme.lower() == "https" else 0.0
    has_at = 1.0 if "@" in norm else 0.0
    has_punycode = 1.0 if "xn--" in host else 0.0
    suspicious_tld = 1.0 if tld in SUSPICIOUS_TLDS else 0.0
    kw_hits = [kw for kw in PHISH_KEYWORDS if kw in lower_full]

    url_len = float(len(norm))
    host_len = float(len(host))
    path_len = float(len(path_query))
    dot_count = float(host.count("."))
    hyphen_count = float(norm.count("-"))
    digit_count = float(sum(ch.isdigit() for ch in norm))
    digit_ratio = digit_count / max(1.0, url_len)
    extra_slashes = 1.0 if "//" in (parsed.path or "") else 0.0
    query_params = float(len([p for p in parsed.query.split("&") if p])) if parsed.query else 0.0

    vec = [
        url_len,
        host_len,
        path_len,
        dot_count,
        hyphen_count,
        digit_count,
        digit_ratio,
        float(subdomain_count),
        is_ip,
        is_https,
        has_at,
        has_punycode,
        suspicious_tld,
        float(len(kw_hits)),
        extra_slashes,
        query_params,
    ]

    signals = [
        {
            "name": "Transport Security",
            "value": "HTTPS" if is_https else "Plain HTTP",
            "status": "safe" if is_https else "warn",
        },
        {
            "name": "Host Type",
            "value": f"Raw IP ({host})" if is_ip else f"Domain ({host})",
            "status": "danger" if is_ip else "safe",
        },
        {
            "name": "TLD Reputation",
            "value": f".{tld}" if tld else "unknown",
            "status": "warn" if suspicious_tld else "safe",
        },
        {
            "name": "Subdomain Depth",
            "value": f"{subdomain_count} subdomain(s)",
            "status": "warn" if subdomain_count >= 2 else "safe",
        },
        {
            "name": "Sensitive Keywords",
            "value": ", ".join(kw_hits[:4]) if kw_hits else "None detected",
            "status": "danger" if len(kw_hits) >= 2 else ("warn" if len(kw_hits) == 1 else "safe"),
        },
        {
            "name": "URL Structure",
            "value": f"{int(url_len)} chars, {int(hyphen_count)} hyphen(s)",
            "status": "warn" if (url_len > 75 or hyphen_count >= 3 or has_at or has_punycode) else "safe",
        },
    ]

    parsed_info = {
        "normalized_url": norm,
        "scheme": parsed.scheme,
        "host": host,
        "path": parsed.path or "/",
        "tld": tld,
    }
    return vec, signals, parsed_info


def _featurize_batch(urls: List[str]) -> np.ndarray:
    return np.array([extract_lexical_features(u)[0] for u in urls], dtype=np.float64)


def train_url_model(
    manifest_path: Path = MANIFEST_PATH,
    out_model_path: Path = URL_MODEL_PATH,
    out_metrics_path: Path = URL_METRICS_PATH,
) -> Dict[str, Any]:
    """Train TF-IDF + lexical LogisticRegression on manifest URLs and evaluate on test split."""
    df = pd.read_csv(manifest_path)
    df = df[df["url"].notna() & (df["url"].astype(str).str.len() > 0)].copy()

    train_df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    train_urls = [normalize_url_input(u) for u in train_df["url"].astype(str).tolist()]
    y_train = train_df["label"].astype(int).to_numpy()

    test_urls = [normalize_url_input(u) for u in test_df["url"].astype(str).tolist()]
    y_test = test_df["label"].astype(int).to_numpy()

    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=6000)
    X_train_tfidf = vectorizer.fit_transform(train_urls)

    scaler = StandardScaler()
    X_train_lex = scaler.fit_transform(_featurize_batch(train_urls))
    X_train = hstack([X_train_tfidf, X_train_lex])

    clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    train_sec = round(time.perf_counter() - t0, 3)

    X_test = hstack([vectorizer.transform(test_urls), scaler.transform(_featurize_batch(test_urls))])
    y_prob = clf.predict_proba(X_test)[:, 1]
    metrics = compute_classification_metrics(y_test, y_prob)

    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "scaler": scaler, "classifier": clf}, out_model_path)
    disk_mb = file_size_mb(out_model_path)

    summary = {
        "model": "url_tfidf_logreg",
        "train_samples": int(len(train_urls)),
        "test_samples": int(len(test_urls)),
        "train_time_sec": train_sec,
        "disk_size_mb": disk_mb,
        **metrics,
    }
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class URLPhishingDetector:
    """Lazy-loading wrapper around the trained URL phishing model."""

    def __init__(self, model_path: Path = URL_MODEL_PATH) -> None:
        self.model_path = model_path
        self._bundle: dict | None = None

    def _ensure_loaded(self) -> dict:
        if self._bundle is not None:
            return self._bundle
        if not self.model_path.exists():
            train_url_model(out_model_path=self.model_path)
        self._bundle = joblib.load(self.model_path)
        return self._bundle

    def predict(self, url: str) -> dict:
        bundle = self._ensure_loaded()
        t0 = time.perf_counter()
        lex_vec, signals, parsed = extract_lexical_features(url)
        x_tfidf = bundle["vectorizer"].transform([parsed["normalized_url"]])
        x_lex = bundle["scaler"].transform(np.array([lex_vec], dtype=np.float64))
        x = hstack([x_tfidf, x_lex])
        probs = bundle["classifier"].predict_proba(x)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p_legit = float(probs[0])
        p_phish = float(probs[1])
        pred = "phishing" if p_phish >= 0.5 else "legitimate"
        return {
            "model": "url_tfidf_logreg",
            "display_name": "URL Phishing Detector (TF-IDF + Lexical ML)",
            "paradigm": "Char N-Gram + Lexical Features",
            "prediction": pred,
            "phishing_probability": round(p_phish, 4),
            "legitimate_probability": round(p_legit, 4),
            "confidence": round(max(p_phish, p_legit), 4),
            "latency_ms": round(latency_ms, 2),
            "disk_mb": file_size_mb(self.model_path),
            "parsed": parsed,
            "signals": signals,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate URL phishing classifier")
    parser.add_argument("--test-url", type=str, default=None, help="Optional URL to classify")
    args = parser.parse_args()

    stats = train_url_model()
    print("URL Model Benchmark:", json.dumps(stats, indent=2))
    if args.test_url:
        det = URLPhishingDetector()
        print("Sample Prediction:", json.dumps(det.predict(args.test_url), indent=2))
