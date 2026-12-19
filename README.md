# Hazard-Aware Route Map

A Flask + Leaflet web app that detects potholes in road photos with a trained RF-DETR model,
saves them at their GPS location, and plans routes that avoid them. Area: Kolkata
(Khardaha, Birati, Dum Dum, Salt Lake, New Town).

## Features
- Drive, Walk, Bike and Train routing (OpenStreetMap graphs, A* search)
- Routes avoid saved potholes; penalty depends on travel mode and time of day
- Report a pothole from your phone with the browser camera and live GPS
- Upload road photos (location read from EXIF GPS)
- Live avatar, turn-by-turn style navigation with rerouting
- Dashcam mode: checks frames, warns the driver, marks new potholes, night enhancement

## Model results (100 held-out IndiaRDD2022 test images)
| Model | Precision | Recall | F1 |
|---|---|---|---|
| Before (old model) | 0.10 | 0.03 | 0.04 |
| After (RF-DETR Small, retrained) | 0.70 | 0.27 | 0.39 |

## Setup
```bash
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and add your Roboflow API key.

## Run
```bash
python app.py            # laptop: http://127.0.0.1:5000
python app.py --phone    # phone on same Wi-Fi (HTTPS, needed for camera and GPS)
```
The first route in a mode downloads the OpenStreetMap graph, so it is slow once, then cached.

## Project files
| File | Purpose |
|---|---|
| app.py | Flask server and API endpoints |
| router.py | Road/rail graphs and hazard-aware routing |
| detector.py | Roboflow pothole detection with caching |
| pothole_db.py | SQLite store of saved potholes |
| geo.py | Reads GPS from photo EXIF |
| evalute.py | Model evaluation (precision, recall, F1, night test) |
| static/index.html | Map, camera, navigation and dashcam UI |

## Dataset
IndiaRDD2022 from Roboflow Universe, the India subset of RDD2022
(Road Damage Detection 2022, CRDDC 2022).
