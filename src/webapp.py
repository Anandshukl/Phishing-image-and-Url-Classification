"""Local web application backend with SQLite auth, scan storage, and inference API."""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import re
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd
import torch
from PIL import Image

from src.dataset import build_transforms
from src.db import UPLOADS_DIR, Database
from src.models import build_model
from src.url_detector import URL_METRICS_PATH, URLPhishingDetector

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.csv"
DETAILS_PATH = OUTPUTS_DIR / "results" / "benchmark_details.json"
HISTORY_PATH = OUTPUTS_DIR / "results" / "training_history.csv"
PLOTS_DIR = OUTPUTS_DIR / "plots"
CKPT_DIR = OUTPUTS_DIR / "checkpoints"

SESSION_COOKIE = "phishvision_session"
MODEL_ORDER = ("mobilenet_v2", "resnet18", "scratch_cnn")
MODEL_META = {
    "mobilenet_v2": {
        "display_name": "MobileNetV2 (Transfer Learning)",
        "short_name": "MobileNetV2",
        "paradigm": "Transfer Learning",
        "description": "Lightweight depthwise-separable CNN pretrained on ImageNet-1K and fine-tuned in 2 stages.",
    },
    "resnet18": {
        "display_name": "ResNet-18 (Transfer Learning)",
        "short_name": "ResNet-18",
        "paradigm": "Transfer Learning",
        "description": "18-layer residual network pretrained on ImageNet-1K with skip connections.",
    },
    "scratch_cnn": {
        "display_name": "ScratchCNN (From Scratch)",
        "short_name": "ScratchCNN",
        "paradigm": "From Scratch",
        "description": "4-stage convolutional network trained solely on the screenshot dataset from random initialization.",
    },
}


class ModelRegistry:
    """Thread-safe cache for loaded PyTorch checkpoints and test samples."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: Dict[str, dict] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.samples: List[dict] = self._load_test_samples()
        self.url_samples: List[dict] = self._load_url_samples()

    def _load_url_samples(self, per_class: int = 4) -> List[dict]:
        if not MANIFEST_PATH.exists():
            return []
        df = pd.read_csv(MANIFEST_PATH)
        test_df = df[(df["split"] == "test") & df["url"].notna() & (df["url"].astype(str).str.len() > 0)]
        phish = test_df[test_df["label"] == 1].head(per_class)
        legit = test_df[test_df["label"] == 0].head(per_class)
        chosen = pd.concat([phish, legit], ignore_index=True)
        out: List[dict] = []
        for idx, row in chosen.iterrows():
            out.append(
                {
                    "id": idx,
                    "url": str(row["url"]),
                    "actual_label": "phishing" if int(row["label"]) == 1 else "legitimate",
                    "brand": str(row.get("brand_normalized", "") or "") if str(row.get("brand_normalized", "")) != "nan" else "",
                }
            )
        return out

    def _load_test_samples(self, per_class: int = 4) -> List[dict]:
        if not MANIFEST_PATH.exists():
            return []
        df = pd.read_csv(MANIFEST_PATH)
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        legit = test_df[test_df["label"] == 0].head(per_class)
        phish = test_df[test_df["label"] == 1].head(per_class)
        chosen = pd.concat([phish, legit], ignore_index=True)

        items: List[dict] = []
        for idx, row in chosen.iterrows():
            rel_local = Path(str(row["local_path"]))
            abs_path = rel_local if rel_local.is_absolute() else (ROOT / rel_local)
            if not abs_path.exists():
                continue
            label_int = int(row["label"])
            brand = str(row.get("brand_normalized", "") or "")
            if brand == "nan":
                brand = ""
            items.append(
                {
                    "id": idx,
                    "filename": abs_path.name,
                    "path": abs_path,
                    "actual_label": "phishing" if label_int == 1 else "legitimate",
                    "brand": brand or "unknown",
                    "image_url": f"/api/sample-image/{idx}",
                }
            )
        return items

    def get_model(self, model_name: str) -> dict:
        with self._lock:
            if model_name in self._models:
                return self._models[model_name]

            ckpt_path = CKPT_DIR / f"{model_name}_best.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            img_size = int(ckpt.get("img_size", 224))
            class_names = ckpt.get("class_names", ["legitimate", "phishing"])

            model = build_model(model_name, num_classes=len(class_names), pretrained=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device).eval()

            _, eval_tf = build_transforms(img_size=img_size)
            disk_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3)

            bundle = {
                "model": model,
                "transform": eval_tf,
                "class_names": class_names,
                "disk_mb": disk_mb,
            }
            self._models[model_name] = bundle
            return bundle

    def predict_pil(self, img: Image.Image, model_name: str) -> dict:
        bundle = self.get_model(model_name)
        rgb = img.convert("RGB")
        tensor = bundle["transform"](rgb).unsqueeze(0).to(self.device)

        with self._lock:
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = bundle["model"](tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
            latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(probs[1] >= 0.5)
        meta = MODEL_META.get(model_name, {})
        return {
            "model": model_name,
            "display_name": meta.get("display_name", model_name),
            "paradigm": meta.get("paradigm", ""),
            "prediction": bundle["class_names"][pred_idx],
            "phishing_probability": round(float(probs[1]), 4),
            "legitimate_probability": round(float(probs[0]), 4),
            "confidence": round(float(max(probs[0], probs[1])), 4),
            "latency_ms": round(latency_ms, 2),
            "disk_mb": bundle["disk_mb"],
        }


REGISTRY = ModelRegistry()
DB = Database()
URL_DETECTOR = URLPhishingDetector()


def _safe_filename(name: str) -> str:
    stem = Path(name).stem
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "screenshot"
    return f"{clean[:48]}_{uuid.uuid4().hex[:8]}.png"


def _save_uploaded_image(user_id: int, img: Image.Image, original_name: str) -> str:
    """Save an uploaded screenshot cleanly under data/uploads/user_<id>/ and return relative path."""
    user_dir = UPLOADS_DIR / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    target = user_dir / _safe_filename(original_name)
    img.convert("RGB").save(target, format="PNG", optimize=True)
    return str(target.relative_to(ROOT))


def build_overview_payload() -> Dict[str, Any]:
    """Assemble dataset statistics, benchmark results, and history for the UI."""
    details: Dict[str, Any] = {}
    if DETAILS_PATH.exists():
        details = json.loads(DETAILS_PATH.read_text(encoding="utf-8"))

    history: List[dict] = []
    if HISTORY_PATH.exists():
        history = pd.read_csv(HISTORY_PATH).to_dict(orient="records")

    dataset_stats: Dict[str, Any] = {
        "source": "shresthsamyak/phishing-website-screenshots",
        "total_images": 0,
        "splits": {},
    }
    if MANIFEST_PATH.exists():
        df = pd.read_csv(MANIFEST_PATH)
        dataset_stats["total_images"] = int(len(df))
        for split_name in ("train", "val", "test"):
            sub = df[df["split"] == split_name]
            dataset_stats["splits"][split_name] = {
                "total": int(len(sub)),
                "legitimate": int((sub["label"] == 0).sum()),
                "phishing": int((sub["label"] == 1).sum()),
            }

    available_models = [
        {
            "id": name,
            **MODEL_META[name],
            "available": (CKPT_DIR / f"{name}_best.pt").exists(),
        }
        for name in MODEL_ORDER
    ]

    plots = []
    plot_descriptions = [
        (
            "efficiency_tradeoffs.png",
            "Performance vs. Efficiency Trade-offs",
            "Compares test Accuracy/F1, total training time, disk footprint, and single-image CPU latency across all three models.",
        ),
        (
            "roc_pr_curves.png",
            "Test ROC & Precision-Recall Curves",
            "Shows discrimination power across all decision thresholds. MobileNetV2 leads with 0.9072 ROC-AUC and 0.9234 PR-AUC.",
        ),
        (
            "confusion_matrices.png",
            "Test Set Confusion Matrices (129 Images)",
            "Exact breakdown of True Negatives, False Positives, False Negatives (missed phishing), and True Positives.",
        ),
        (
            "training_curves.png",
            "Validation Loss & F1 Progression",
            "Tracks convergence across 6 epochs. Transfer models jump rapidly after unfreezing the backbone at Epoch 3.",
        ),
    ]
    for fname, title, desc in plot_descriptions:
        if (PLOTS_DIR / fname).exists():
            plots.append({"filename": fname, "title": title, "description": desc, "url": f"/api/plot/{fname}"})

    url_benchmark: Dict[str, Any] = {}
    if URL_METRICS_PATH.exists():
        url_benchmark = json.loads(URL_METRICS_PATH.read_text(encoding="utf-8"))

    return {
        "device": str(REGISTRY.device),
        "dataset": dataset_stats,
        "models": available_models,
        "benchmark": details,
        "url_benchmark": url_benchmark,
        "history": history,
        "plots": plots,
    }


class AppHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving UI, auth, scan vault, admin, and inference APIs."""

    server_version = "PhishVisionUI/2.0"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _get_session_token(self) -> str:
        raw_cookie = self.headers.get("Cookie", "")
        if not raw_cookie:
            return ""
        cookie = SimpleCookie()
        cookie.load(raw_cookie)
        morsel = cookie.get(SESSION_COOKIE)
        return morsel.value if morsel else ""

    def _current_user(self) -> Optional[dict]:
        return DB.get_user_by_session(self._get_session_token())

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_json(
        self,
        payload: Any,
        status: int = HTTPStatus.OK,
        set_cookie: Optional[str] = None,
    ) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if set_cookie is not None:
            self.send_header("Set-Cookie", set_cookie)
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _require_user(self) -> Optional[dict]:
        user = self._current_user()
        if user is None:
            self._send_json({"error": "Authentication required"}, status=HTTPStatus.UNAUTHORIZED)
            return None
        return user

    def _require_admin(self) -> Optional[dict]:
        user = self._require_user()
        if user is None:
            return None
        if user["role"] != "admin":
            self._send_json({"error": "Admin privileges required"}, status=HTTPStatus.FORBIDDEN)
            return None
        return user

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/" or route == "/index.html":
            self._send_file(WEB_DIR / "index.html")
            return

        if route == "/api/auth/me":
            self._send_json({"user": self._current_user()})
            return

        if route == "/api/overview":
            self._send_json(build_overview_payload())
            return

        if route == "/api/samples":
            public_samples = [
                {
                    "id": s["id"],
                    "filename": s["filename"],
                    "actual_label": s["actual_label"],
                    "brand": s["brand"],
                    "image_url": s["image_url"],
                }
                for s in REGISTRY.samples
            ]
            self._send_json({"samples": public_samples, "url_samples": REGISTRY.url_samples})
            return

        if route.startswith("/api/sample-image/"):
            try:
                sample_id = int(route.rsplit("/", 1)[-1])
                match = next((s for s in REGISTRY.samples if s["id"] == sample_id), None)
                if match is None:
                    self._send_json({"error": "Sample not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_file(match["path"])
            except ValueError:
                self._send_json({"error": "Invalid sample id"}, status=HTTPStatus.BAD_REQUEST)
            return

        if route.startswith("/api/plot/"):
            fname = Path(route.rsplit("/", 1)[-1]).name
            self._send_file(PLOTS_DIR / fname)
            return

        if route == "/api/download-pptx":
            pptx_path = ROOT / "PhishVision_Academic_Presentation.pptx"
            if not pptx_path.exists():
                self._send_json({"error": "Presentation file not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = pptx_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type",
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            )
            self.send_header("Content-Disposition", 'attachment; filename="PhishVision_Academic_Presentation.pptx"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if route == "/api/scans":
            user = self._require_user()
            if user is None:
                return
            qs = parse_qs(parsed.query)
            scope = qs.get("scope", ["mine"])[0]
            pred_filter = qs.get("prediction", ["all"])[0]
            scan_type_filter = qs.get("scan_type", ["all"])[0]
            q = qs.get("q", [""])[0]
            filter_uid_raw = qs.get("user_id", [""])[0]
            filter_uid = int(filter_uid_raw) if filter_uid_raw.isdigit() else None

            scans = DB.list_scans(
                viewer_user_id=user["id"],
                viewer_role=user["role"],
                scope=scope,
                prediction_filter=pred_filter,
                scan_type_filter=scan_type_filter,
                query=q,
                filter_user_id=filter_uid,
            )
            self._send_json({"scans": scans})
            return

        if route.startswith("/api/scan-image/"):
            user = self._require_user()
            if user is None:
                return
            try:
                scan_id = int(route.rsplit("/", 1)[-1])
            except ValueError:
                self._send_json({"error": "Invalid scan id"}, status=HTTPStatus.BAD_REQUEST)
                return
            scan = DB.get_scan(scan_id)
            if scan is None:
                self._send_json({"error": "Scan not found"}, status=HTTPStatus.NOT_FOUND)
                return
            if user["role"] != "admin" and scan["user_id"] != user["id"]:
                self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                return
            img_path = Path(scan["saved_image_path"])
            abs_path = img_path if img_path.is_absolute() else (ROOT / img_path)
            self._send_file(abs_path)
            return

        if route == "/api/admin/users":
            admin = self._require_admin()
            if admin is None:
                return
            self._send_json({"users": DB.list_users_with_stats()})
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        try:
            body = self._read_json()
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        # ---------- Auth Routes ----------
        if route == "/api/auth/register":
            try:
                user = DB.create_user(
                    username=str(body.get("username", "")),
                    password=str(body.get("password", "")),
                    email=str(body.get("email", "")),
                    role="analyst",
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            token = DB.create_session(user["id"])
            cookie_hdr = f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax"
            self._send_json({"user": user}, status=HTTPStatus.CREATED, set_cookie=cookie_hdr)
            return

        if route == "/api/auth/login":
            user = DB.authenticate(
                username=str(body.get("username", "")),
                password=str(body.get("password", "")),
            )
            if user is None:
                self._send_json({"error": "Invalid username or password."}, status=HTTPStatus.UNAUTHORIZED)
                return
            token = DB.create_session(user["id"])
            cookie_hdr = f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax"
            self._send_json({"user": user}, set_cookie=cookie_hdr)
            return

        if route == "/api/auth/logout":
            DB.delete_session(self._get_session_token())
            clear_cookie = f"{SESSION_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"
            self._send_json({"ok": True}, set_cookie=clear_cookie)
            return

        # ---------- URL Phishing Prediction (Requires Login + Saves to DB) ----------
        if route == "/api/predict-url":
            user = self._require_user()
            if user is None:
                return

            raw_url = str(body.get("url", "") or "").strip()
            notes = str(body.get("notes", "") or "")
            actual_label = body.get("actual_label")
            if actual_label not in ("phishing", "legitimate", None):
                actual_label = None

            try:
                result = URL_DETECTOR.predict(raw_url)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            norm_url = result["parsed"]["normalized_url"]
            host = result["parsed"]["host"]
            saved_scan = DB.record_scan(
                user_id=user["id"],
                source_type="test_url" if actual_label else "custom_url",
                filename=host or norm_url,
                saved_image_path="",
                model_mode="url_tfidf_logreg",
                results=[result],
                actual_label=actual_label,
                notes=notes,
                scan_type="url",
                target_url=norm_url,
            )
            self._send_json(
                {
                    "scan": saved_scan,
                    "actual_label": actual_label,
                    "result": result,
                }
            )
            return

        # ---------- Prediction (Requires Login + Saves to DB) ----------
        if route == "/api/predict":
            user = self._require_user()
            if user is None:
                return

            selected_model = str(body.get("model", "mobilenet_v2"))
            if selected_model == "all":
                models_to_run = [m for m in MODEL_ORDER if (CKPT_DIR / f"{m}_best.pt").exists()]
            elif selected_model in MODEL_META:
                models_to_run = [selected_model]
            else:
                self._send_json({"error": f"Unknown model: {selected_model}"}, status=HTTPStatus.BAD_REQUEST)
                return

            notes = str(body.get("notes", "") or "")
            actual_label = None
            img: Optional[Image.Image] = None
            source_type = "upload"
            filename = str(body.get("filename", "uploaded_screenshot.png") or "uploaded_screenshot.png")
            saved_rel_path = ""

            if body.get("sample_id") is not None:
                try:
                    sid = int(body["sample_id"])
                    match = next((s for s in REGISTRY.samples if s["id"] == sid), None)
                    if match is None:
                        self._send_json({"error": "Sample not found"}, status=HTTPStatus.NOT_FOUND)
                        return
                    actual_label = match["actual_label"]
                    source_type = "test_sample"
                    filename = match["filename"]
                    saved_rel_path = str(match["path"].relative_to(ROOT))
                    with Image.open(match["path"]) as opened:
                        img = opened.copy()
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": f"Failed to load sample: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                    return
            elif body.get("image_base64"):
                try:
                    raw_b64 = str(body["image_base64"])
                    if "," in raw_b64:
                        raw_b64 = raw_b64.split(",", 1)[1]
                    img_bytes = base64.b64decode(raw_b64)
                    with Image.open(io.BytesIO(img_bytes)) as opened:
                        img = opened.copy()
                    saved_rel_path = _save_uploaded_image(user["id"], img, filename)
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": f"Invalid image data: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                    return
            else:
                self._send_json({"error": "Provide sample_id or image_base64"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                results = [REGISTRY.predict_pil(img, m) for m in models_to_run]
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            saved_scan = DB.record_scan(
                user_id=user["id"],
                source_type=source_type,
                filename=filename,
                saved_image_path=saved_rel_path,
                model_mode=selected_model,
                results=results,
                actual_label=actual_label,
                notes=notes,
            )

            self._send_json(
                {
                    "scan": saved_scan,
                    "actual_label": actual_label,
                    "results": results,
                }
            )
            return

        # ---------- Admin Create User ----------
        if route == "/api/admin/users":
            admin = self._require_admin()
            if admin is None:
                return
            try:
                created = DB.create_user(
                    username=str(body.get("username", "")),
                    password=str(body.get("password", "")),
                    email=str(body.get("email", "")),
                    role=str(body.get("role", "analyst")),
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"user": created}, status=HTTPStatus.CREATED)
            return

        if route.startswith("/api/admin/users/") and route.endswith("/role"):
            admin = self._require_admin()
            if admin is None:
                return
            parts = route.strip("/").split("/")
            try:
                target_id = int(parts[3])
                new_role = str(body.get("role", ""))
                if target_id == admin["id"] and new_role != "admin":
                    self._send_json({"error": "Cannot demote your own admin account."}, status=HTTPStatus.BAD_REQUEST)
                    return
                updated = DB.update_user_role(target_id, new_role)
                if updated is None:
                    self._send_json({"error": "User not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"user": updated})
            except (ValueError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route.startswith("/api/scans/"):
            user = self._require_user()
            if user is None:
                return
            try:
                scan_id = int(route.rsplit("/", 1)[-1])
                deleted_rel = DB.delete_scan(scan_id, user["id"], user["role"])
            except ValueError:
                self._send_json({"error": "Invalid scan id"}, status=HTTPStatus.BAD_REQUEST)
                return
            except PermissionError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.FORBIDDEN)
                return

            if deleted_rel is None:
                self._send_json({"error": "Scan not found"}, status=HTTPStatus.NOT_FOUND)
                return

            # Only remove uploaded copies inside data/uploads/, never test dataset images
            candidate = ROOT / deleted_rel
            if UPLOADS_DIR in candidate.resolve().parents and candidate.exists():
                candidate.unlink(missing_ok=True)
            self._send_json({"ok": True})
            return

        if route.startswith("/api/admin/users/"):
            admin = self._require_admin()
            if admin is None:
                return
            try:
                target_id = int(route.rsplit("/", 1)[-1])
            except ValueError:
                self._send_json({"error": "Invalid user id"}, status=HTTPStatus.BAD_REQUEST)
                return
            if target_id == admin["id"]:
                self._send_json({"error": "Cannot delete your own active admin account."}, status=HTTPStatus.BAD_REQUEST)
                return
            deleted = DB.delete_user(target_id)
            if not deleted:
                self._send_json({"error": "User not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"ok": True})
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    """Start the local web server and optionally open the browser."""
    server = ThreadingHTTPServer((host, port), AppHandler)
    url = f"http://{host}:{port}"
    print(f"PhishVision UI running at: {url}")
    print("Press Ctrl+C to stop the server.")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the interactive Phishing Screenshot Classifier Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
