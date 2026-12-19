"""Reads the GPS location that phone cameras save inside photos (EXIF data)."""
from PIL import Image

GPS_IFD = 0x8825  # where EXIF keeps the GPS block
# keys inside the GPS block
LAT_REF, LAT, LON_REF, LON = 1, 2, 3, 4


def _to_degrees(dms) -> float:
    """EXIF stores (degrees, minutes, seconds); convert to decimal degrees."""
    d, m, s = (float(x) for x in dms)
    return d + m / 60.0 + s / 3600.0


def get_photo_gps(image_path: str) -> tuple[float, float] | None:
    """Returns (lat, lon) from the photo, or None if the photo has no location."""
    try:
        with Image.open(image_path) as img:
            gps = img.getexif().get_ifd(GPS_IFD)
    except Exception:
        return None

    if not gps or LAT not in gps or LON not in gps:
        return None

    try:
        lat = _to_degrees(gps[LAT])
        lon = _to_degrees(gps[LON])
    except (TypeError, ValueError, ZeroDivisionError):
        return None

    if str(gps.get(LAT_REF, "N")).upper().startswith("S"):
        lat = -lat
    if str(gps.get(LON_REF, "E")).upper().startswith("W"):
        lon = -lon

    if lat == 0.0 and lon == 0.0:  # some phones write 0,0 when location was off
        return None
    return round(lat, 6), round(lon, 6)


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        print(path, "->", get_photo_gps(path) or "no GPS in this photo")