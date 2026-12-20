"""Save every road in the county the car is in, so names work later with no signal."""
import math
import threading
import time

import requests

from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.road_name import ZOOM
from openpilot.selfdrive.navigation.tiles import RemoteTiles

MAX_TILES = 4000
_lock = threading.Lock()
_button = "Download"
_detail = "Saves the street names for the county you are in. Needs internet and GPS. A very large county is skipped."
_running = False


def county_button() -> str:
  with _lock:
    return _button


def county_detail() -> str:
  with _lock:
    return _detail


def start_county_download() -> None:
  global _running, _button, _detail
  with _lock:
    if _running:
      return
    _running = True
    _button = "Working"
    _detail = "Finding the county from GPS."
  threading.Thread(target=_run, name="county_download", daemon=True).start()


def _set(button: str, detail: str) -> None:
  global _button, _detail
  with _lock:
    _button = button
    _detail = detail


def _gps(sm):
  """A recent fix, including one from the last minute while parked in settings."""
  import time
  now = time.monotonic()
  sources = [name for name in ("gpsLocationExternal", "gpsLocation")
             if sm.valid[name] and sm[name].hasFix and 0 <= now - sm.recv_time[name] < 60]
  return max(sources, key=lambda name: sm.logMonoTime[name]) if sources else None


def _tiles(south: float, north: float, west: float, east: float, zoom: int) -> list[tuple[int, int, int]]:
  count = 1 << zoom

  def point(longitude: float, latitude: float) -> tuple[int, int]:
    x = int((longitude + 180.0) / 360.0 * count) % count
    y_norm = (1.0 - math.asinh(math.tan(math.radians(latitude))) / math.pi) / 2.0
    return x, min(count - 1, max(0, int(y_norm * count)))

  left, top = point(west, north)
  right, bottom = point(east, south)
  if right < left or bottom < top:
    return []
  return [(zoom, x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)]


def _run() -> None:
  global _running
  try:
    _set("Working", "Finding the county from GPS.")
    from openpilot.selfdrive.ui.ui_state import ui_state

    source = None
    for _ in range(90):
      source = _gps(ui_state.sm)
      if source is not None:
        break
      _set("No GPS", "Waiting for GPS. It will start on its own once there is a fix.")
      time.sleep(2)
    if source is None:
      _set("No GPS", "Still no GPS. Press the button again outside, with a view of the sky.")
      return
    gps = ui_state.sm[source]
    reply = requests.get(
      "https://nominatim.openstreetmap.org/reverse",
      params={"lat": float(gps.latitude), "lon": float(gps.longitude), "format": "json", "zoom": 10},
      headers={"User-Agent": "jvePilot/1.0"},
      timeout=20,
    )
    reply.raise_for_status()
    payload = reply.json()
    box = payload.get("boundingbox") or []
    if len(box) != 4:
      _set("Failed", "Could not find the county. Try again with internet.")
      return
    south, north, west, east = (float(value) for value in box)
    address = payload.get("address") or {}
    name = address.get("county") or address.get("state") or "this area"
    tiles = _tiles(south, north, west, east, ZOOM)
    if not tiles or len(tiles) > MAX_TILES:
      _set("Too big", f"{name} is too big to save. Drive the roads instead and they will download as you go.")
      return
    _set("Saving", f"Saving {name}.")
    archive = PMTiles(RemoteTiles())
    try:
      step = 40
      for start in range(0, len(tiles), step):
        archive.prefetch(tiles[start:start + step])
        done = min(start + step, len(tiles))
        _set("Saving", f"Saving {name}. {done} of {len(tiles)}.")
    finally:
      archive.close()
    _set("Saved", f"Saved {name}. Those roads keep their names with no signal.")
  except Exception:
    _set("Failed", "The download did not finish. Check the internet and try again.")
  finally:
    with _lock:
      _running = False
