import hashlib
import math
import os
from flask import Flask, jsonify, request, send_from_directory
import networkx as nx
from werkzeug.utils import secure_filename
from detector import detect_road_hazards
from pothole_db import add_detections, get_potholes, delete_pothole
from geo import get_photo_gps
from router import DEFAULT_PLACE, VALID_MODES, VALID_TIMES, plan_hazard_aware_route, preload_graphs

DEBUG = True

app = Flask(__name__)
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _parse_finite_float(raw_value, field_name: str) -> float:
    if raw_value is None or str(raw_value).strip() == "":
        raise ValueError(f"{field_name} is required")
    val = float(raw_value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be a finite number")
    return val


def _validate_conf(conf: float) -> None:
    if not (0.0 < conf < 1.0):
        raise ValueError("conf must be strictly between 0 and 1 (for example, 0.5)")


def _validate_coords(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> None:
    if not (-90.0 <= start_lat <= 90.0 and -90.0 <= end_lat <= 90.0):
        raise ValueError("Latitude must be between -90 and 90")
    if not (-180.0 <= start_lon <= 180.0 and -180.0 <= end_lon <= 180.0):
        raise ValueError("Longitude must be between -180 and 180")
    if math.isclose(start_lat, end_lat, abs_tol=1e-6) and math.isclose(start_lon, end_lon, abs_tol=1e-6):
        raise ValueError("Start and end coordinates must be distinct")


def _validate_mode_and_time(travel_mode: str, time_of_day: str) -> tuple[str, str]:
    mode = str(travel_mode or "drive").lower().strip()
    tod = str(time_of_day or "night").lower().strip()
    if mode not in VALID_MODES:
        raise ValueError(f"travel_mode must be one of {VALID_MODES}")
    if tod not in VALID_TIMES:
        raise ValueError(f"time_of_day must be one of {VALID_TIMES}")
    return mode, tod


def _resolve_uploaded_or_default_image() -> tuple[str, str]:
    """Returns (resolved_path, error_message). If error_message is non-empty, reject request."""
    uploaded = request.files.get("road_image")
    if uploaded and uploaded.filename:
        safe_name = secure_filename(uploaded.filename)
        _, ext = os.path.splitext(safe_name.lower())
        if not safe_name or ext not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            return "", f"Unsupported image format. Allowed types: {allowed}"
        content = uploaded.read()
        digest = hashlib.sha1(content).hexdigest()[:16]
        save_path = os.path.join(UPLOAD_DIR, f"{digest}{ext}")
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(content)
        return save_path, ""

    default_path = os.path.join(os.path.dirname(__file__), "potholes_test.jpg")
    if not os.path.exists(default_path):
        return "", f"Default test image not found: {default_path}"
    return default_path, ""


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/detect", methods=["POST"])
def api_detect():
    try:
        data = request.get_json(silent=True) or {}
        source = request.form if request.form else data
        raw_conf = source.get("conf", request.args.get("conf", 0.5))
        conf = _parse_finite_float(raw_conf, "conf")
        _validate_conf(conf)

        image_path, img_err = _resolve_uploaded_or_default_image()
        if img_err:
            status = 404 if "not found" in img_err.lower() else 400
            return jsonify({"ok": False, "error": img_err}), status

        detection = detect_road_hazards(image_path, confidence_threshold=conf)
        return jsonify({
            "ok": True,
            "image_used": os.path.basename(image_path),
            "confidence_threshold": conf,
            "has_pothole": detection.get("has_pothole", False),
            "pothole_count": detection.get("pothole_count", 0),
            "has_obstacle": detection.get("has_obstacle", False),
            "obstacle_count": detection.get("obstacle_count", 0),
            "obstacle_types": detection.get("obstacle_types", []),
            "count": detection.get("count", 0),
            "potholes": detection.get("potholes", []),
            "obstacles": detection.get("obstacles", []),
            "predictions": detection.get("predictions", []),
        })
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Detection service error: {exc}"}), 502


@app.route("/api/route", methods=["POST"])
def api_route():
    try:
        data = request.get_json(silent=True)
        if request.content_type and "application/json" in request.content_type and data is None:
            return jsonify({"ok": False, "error": "Malformed JSON request body"}), 400

        source = request.form if request.form else (data or {})
        place = str(source.get("place", DEFAULT_PLACE)).strip() or DEFAULT_PLACE
        if len(place) > 120:
            return jsonify({"ok": False, "error": "place must be 120 characters or fewer"}), 400

        travel_mode, time_of_day = _validate_mode_and_time(
            source.get("travel_mode", "drive"),
            source.get("time_of_day", "night"),
        )

        start_lat = _parse_finite_float(source.get("start_lat", 22.7210), "start_lat")
        start_lon = _parse_finite_float(source.get("start_lon", 88.3740), "start_lon")
        end_lat = _parse_finite_float(source.get("end_lat", 22.7295), "end_lat")
        end_lon = _parse_finite_float(source.get("end_lon", 88.3810), "end_lon")
        conf = _parse_finite_float(source.get("conf", 0.5), "conf")

        _validate_coords(start_lat, start_lon, end_lat, end_lon)
        _validate_conf(conf)

        image_path, img_err = _resolve_uploaded_or_default_image()
        if img_err:
            status = 404 if "not found" in img_err.lower() else 400
            return jsonify({"ok": False, "error": img_err}), status

        route_result = plan_hazard_aware_route(
            start_coords=(start_lat, start_lon),
            end_coords=(end_lat, end_lon),
            hazard_image_path=image_path,
            confidence_threshold=conf,
            place=place,
            travel_mode=travel_mode,
            time_of_day=time_of_day,
        )

        return jsonify({
            "ok": True,
            "place": place,
            "image_used": os.path.basename(image_path),
            "result": route_result,
        })
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except nx.NetworkXNoPath:
        return jsonify({"ok": False, "error": "No path found between start and end coordinates for this mode"}), 422
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Routing or hazard evaluation error: {exc}"}), 502


# ---------------------------------------------------------------- pothole map (Step 3)

STORE_MIN_CONF = 0.1  # save everything the model finds; the map/router filter by confidence later


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload a road photo -> read its GPS -> detect potholes -> save them on the map.
    If the photo has no GPS, send lat and lon in the form (e.g. from a map click)."""
    try:
        photo = request.files.get("photo")
        if not photo or not photo.filename:
            return jsonify({"ok": False, "error": "No photo uploaded (form field name must be 'photo')"}), 400

        _, ext = os.path.splitext(secure_filename(photo.filename).lower())
        if ext not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            return jsonify({"ok": False, "error": f"Unsupported image type. Allowed: {allowed}"}), 400

        content = photo.read()
        digest = hashlib.sha1(content).hexdigest()[:16]
        save_name = f"{digest}{ext}"
        save_path = os.path.join(UPLOAD_DIR, save_name)
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(content)

        # 1) location: live phone location (Report pothole here) > photo's GPS > map click
        location = None
        source = ""
        if request.form.get("prefer_given_location") == "1" and request.form.get("lat") and request.form.get("lon"):
            location = (
                _parse_finite_float(request.form.get("lat"), "lat"),
                _parse_finite_float(request.form.get("lon"), "lon"),
            )
            source = "live location"
        if location is None:
            location = get_photo_gps(save_path)
            source = "photo GPS"
        if location is None:
            if request.form.get("lat") and request.form.get("lon"):
                location = (
                    _parse_finite_float(request.form.get("lat"), "lat"),
                    _parse_finite_float(request.form.get("lon"), "lon"),
                )
                source = "map click"
            else:
                return jsonify({
                    "ok": False,
                    "needs_location": True,
                    "error": "This photo has no GPS location. Click the map where it was taken, then upload again.",
                }), 422
        lat, lon = location

        # 2) detection (cached per photo, so re-uploading costs nothing)
        detection = detect_road_hazards(save_path, confidence_threshold=STORE_MIN_CONF)
        found = detection.get("predictions", [])

        # 3) save each hazard at the photo's location (skip if this photo was already added)
        already = any(p["image"] == save_name for p in get_potholes(0.0))
        saved = 0 if already else add_detections(lat, lon, found, save_name)

        return jsonify({
            "ok": True,
            "lat": lat,
            "lon": lon,
            "location_source": source,
            "found": len(found),
            "saved": saved,
            "already_uploaded": already,
            "pothole_count": detection.get("pothole_count", 0),
            "obstacle_count": detection.get("obstacle_count", 0),
            "image": save_name,
        })
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Upload or detection error: {exc}"}), 502


@app.route("/api/potholes", methods=["GET"])
def api_potholes():
    """All saved hazards at or above ?conf= (default 0.5), for drawing on the map."""
    try:
        conf = _parse_finite_float(request.args.get("conf", 0.5), "conf")
        items = get_potholes(conf)
        return jsonify({"ok": True, "count": len(items), "potholes": items})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/potholes/<int:pothole_id>", methods=["DELETE"])
def api_delete_pothole(pothole_id: int):
    """Remove one saved hazard (e.g. it was repaired, or a wrong detection)."""
    if delete_pothole(pothole_id):
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "Not found"}), 404


@app.route("/uploads/<path:name>")
def uploaded_file(name):
    """Lets the map show the original photo in a pothole's popup."""
    return send_from_directory(UPLOAD_DIR, name)


def _lan_ip() -> str:
    """This laptop's address on the Wi-Fi network (what the phone should open)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no data is sent; this just picks the right network card
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    import sys

    # python app.py          -> laptop only, http://127.0.0.1:5000, auto-reload on save
    # python app.py --phone  -> also reachable from your phone on the same Wi-Fi, over https
    #                           (phones only allow camera + location on https pages)
    phone_mode = "--phone" in sys.argv
    use_debug = DEBUG and not phone_mode  # never expose the debugger to the network

    if not use_debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        print("Loading road networks (first run downloads them once; later runs take seconds)...")
        preload_graphs()
        print("Road networks ready.")

    if phone_mode:
        ip = _lan_ip()
        print()
        print("=" * 60)
        print(f"  On your phone (same Wi-Fi), open:  https://{ip}:5000")
        print("  It will warn the connection is not private:")
        print("  tap Advanced -> Proceed. That's expected for a home test server.")
        print("=" * 60)
        print()
        app.run(host="0.0.0.0", port=5000, debug=False, ssl_context="adhoc")
    else:
        app.run(debug=DEBUG, port=5000)