import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from inference_sdk import InferenceConfiguration, InferenceHTTPClient

# Optional: put ROBOFLOW_API_KEY=... in a .env file next to this script (pip install python-dotenv).
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"), override=True)
except ImportError:
    pass

# Never hard-code the key here: anyone who sees this file (GitHub, a friend, a chat) could use it.
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "").strip()
ROBOFLOW_API_URL = os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com").strip()
WORKSPACE_NAME = os.environ.get("ROBOFLOW_WORKSPACE", "noob-z").strip()
POTHOLE_WORKFLOW_ID = os.environ.get("ROBOFLOW_POTHOLE_WORKFLOW", "potholes-mz5o4-odlyu").strip()
OBSTACLE_WORKFLOW_ID = os.environ.get("ROBOFLOW_OBSTACLE_WORKFLOW", "").strip()

DETECTION_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "detections")
os.makedirs(DETECTION_CACHE_DIR, exist_ok=True)

POTHOLE_KEYWORDS = ("pothole", "pot-hole", "pot-pot", "pot_hole", "crack")
OBSTACLE_KEYWORDS = (
    "obstacle", "barrier", "barricade", "cone", "speed_breaker", "speed breaker", "bump",
    "debris", "vehicle", "car", "bike", "motorcycle", "person", "pedestrian", "animal",
    "cow", "dog", "tree", "waterlog",
)

_client: InferenceHTTPClient | None = None
_client_lock = threading.Lock()
_raw_cache: dict[tuple[str, str], list[dict]] = {}


def _get_client() -> InferenceHTTPClient:
    """Builds the Roboflow client once and reuses it (keeps the HTTPS connection warm)."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                if not ROBOFLOW_API_KEY:
                    raise RuntimeError(
                        "ROBOFLOW_API_KEY is not set. Put it in a .env file or set it as an environment variable."
                    )
                _client = InferenceHTTPClient(api_url=ROBOFLOW_API_URL, api_key=ROBOFLOW_API_KEY).configure(
                    InferenceConfiguration(api_key_transport="header")
                )
    return _client


def _file_digest(image_path: str) -> str:
    h = hashlib.sha1()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:20]


def _extract_raw_predictions(payload) -> list[dict]:
    items: list[dict] = []

    def _walk(node):
        if isinstance(node, dict):
            if "predictions" in node and isinstance(node["predictions"], list):
                items.extend(p for p in node["predictions"] if isinstance(p, dict))
            for val in node.values():
                if isinstance(val, (dict, list)):
                    _walk(val)
        elif isinstance(node, list):
            for elem in node:
                if isinstance(elem, (dict, list)):
                    _walk(elem)

    _walk(payload)
    return items


def _normalize_prediction(pred: dict, source: str, default_category: str) -> dict:
    cls_name = str(pred.get("class", pred.get("class_name", "unknown"))).strip()
    cls_lower = cls_name.lower()
    conf = float(pred.get("confidence", 0.0) or 0.0)

    if any(k in cls_lower for k in POTHOLE_KEYWORDS):
        category = "pothole"
    elif any(k in cls_lower for k in OBSTACLE_KEYWORDS):
        category = "obstacle"
    else:
        category = default_category

    return {
        "class": cls_name,
        "category": category,
        "source": source,
        "confidence": round(conf, 4),
        "x": pred.get("x"),
        "y": pred.get("y"),
        "width": pred.get("width"),
        "height": pred.get("height"),
    }


def _raw_predictions(image_path: str, digest: str, workflow_id: str) -> list[dict]:
    """Calls Roboflow at most ONCE per (image content, workflow), even across server restarts.
    The confidence threshold is applied afterwards, so changing it never calls the API again."""
    key = (digest, workflow_id)
    if key in _raw_cache:
        return _raw_cache[key]

    disk_path = os.path.join(DETECTION_CACHE_DIR, f"{digest}_{workflow_id}.json")
    if os.path.exists(disk_path):
        with open(disk_path, "r", encoding="utf-8") as f:
            preds = json.load(f)
    else:
        result = _get_client().run_workflow(
            workspace_name=WORKSPACE_NAME,
            workflow_id=workflow_id,
            images={"image": image_path},
        )
        preds = _extract_raw_predictions(result)
        try:
            with open(disk_path, "w", encoding="utf-8") as f:
                json.dump(preds, f)
        except (OSError, TypeError):
            pass

    _raw_cache[key] = preds
    return preds


def detect_road_hazards(image_path: str, confidence_threshold: float = 0.5) -> dict:
    """Detects both potholes and road obstacles above confidence_threshold."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    digest = _file_digest(image_path)

    # Run the pothole and obstacle workflows at the same time instead of one after the other.
    jobs = [("pothole_workflow", "pothole", POTHOLE_WORKFLOW_ID)]
    if OBSTACLE_WORKFLOW_ID:
        jobs.append(("obstacle_workflow", "obstacle", OBSTACLE_WORKFLOW_ID))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        raw_results = list(pool.map(lambda j: _raw_predictions(image_path, digest, j[2]), jobs))

    pothole_preds: list[dict] = []
    obstacle_preds: list[dict] = []
    for (source, default_category, _), raw in zip(jobs, raw_results):
        for pred in raw:
            norm = _normalize_prediction(pred, source=source, default_category=default_category)
            if norm["confidence"] < confidence_threshold:
                continue
            if default_category == "pothole":
                # Primary workflow: obstacles stay obstacles, everything else counts as a pothole.
                if norm["category"] == "obstacle":
                    obstacle_preds.append(norm)
                else:
                    norm["category"] = "pothole"
                    pothole_preds.append(norm)
            else:
                # Obstacle workflow: potholes stay potholes, everything else counts as an obstacle.
                if norm["category"] == "pothole":
                    pothole_preds.append(norm)
                else:
                    norm["category"] = "obstacle"
                    obstacle_preds.append(norm)

    obstacle_types = sorted({item["class"] for item in obstacle_preds})
    all_preds = pothole_preds + obstacle_preds

    return {
        "has_pothole": len(pothole_preds) > 0,
        "pothole_count": len(pothole_preds),
        "has_obstacle": len(obstacle_preds) > 0,
        "obstacle_count": len(obstacle_preds),
        "obstacle_types": obstacle_types,
        "count": len(all_preds),
        "potholes": pothole_preds,
        "obstacles": obstacle_preds,
        "predictions": all_preds,
    }


def detect_potholes(image_path: str, confidence_threshold: float = 0.5) -> dict:
    """Backward-compatible wrapper returning hazard counts and predictions."""
    return detect_road_hazards(image_path, confidence_threshold=confidence_threshold)