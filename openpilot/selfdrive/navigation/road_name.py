"""Current road name from the cached map tiles. Blank until that area has been downloaded."""
import math
import threading
import time

import numpy as np

from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.tiles import RemoteTiles
from openpilot.selfdrive.navigation.vector_tile import decode_roads

ZOOM = 15
MAX_DISTANCE_M = 20.0
EARTH_CIRCUMFERENCE = 40075016.68557849

_name = ""
_lock = threading.Lock()
_started = False


def road_name() -> str:
  with _lock:
    return _name


def start_road_names() -> None:
  global _started
  if _started:
    return
  _started = True
  threading.Thread(target=_loop, name="road_name", daemon=True).start()


def _loop() -> None:
  global _name
  from openpilot.selfdrive.navigation.helpers import latest_gps_source
  from openpilot.selfdrive.ui.ui_state import ui_state

  reader = None
  params = None
  while True:
    try:
      if params is None:
        from openpilot.common.params import Params
        params = Params()
      if not params.get_bool("StreetNames"):
        with _lock:
          _name = ""
        time.sleep(1)
        continue
      source = latest_gps_source(ui_state.sm)
      if source is None:
        with _lock:
          _name = ""
        time.sleep(1)
        continue
      gps = ui_state.sm[source]
      from openpilot.selfdrive.navigation.street_cache import nearest_name
      found = nearest_name(float(gps.longitude), float(gps.latitude))
      if not found:
        if reader is None:
          reader = _Reader()
        found = reader.lookup(float(gps.longitude), float(gps.latitude))
      # No match means the car is not on a saved road. Clear it.
      with _lock:
        _name = found or ""
    except Exception:
      reader = None
      with _lock:
        _name = ""
    time.sleep(1)


class _Reader:
  def __init__(self):
    self.archive = PMTiles(RemoteTiles())
    self.zoom = min(max(ZOOM, self.archive.min_zoom), self.archive.max_zoom)
    self._tile = None
    self._segments: list[tuple[np.ndarray, np.ndarray, str]] = []

  def lookup(self, longitude: float, latitude: float) -> str:
    count = 1 << self.zoom
    x_norm = (longitude + 180.0) / 360.0
    y_norm = (1.0 - math.asinh(math.tan(math.radians(latitude))) / math.pi) / 2.0
    x = int(x_norm * count) % count
    y = int(y_norm * count)
    if not 0 <= y < count:
      return ""
    if self._tile != (x, y):
      self._segments = self._load(x, y)
      self._tile = (x, y)
    if not self._segments:
      return ""
    point = np.array([x_norm, y_norm])
    scale = EARTH_CIRCUMFERENCE * math.cos(math.radians(latitude))
    best_distance = MAX_DISTANCE_M + 1.0
    best = ""
    for start, end, name in self._segments:
      span = end - start
      length = float(span @ span) or 1e-18
      along = min(1.0, max(0.0, float((point - start) @ span) / length))
      distance = float(np.linalg.norm(point - (start + along * span))) * scale
      if distance < best_distance:
        best_distance = distance
        best = name
    return best if best_distance <= MAX_DISTANCE_M else ""

  def _load(self, x: int, y: int) -> list[tuple[np.ndarray, np.ndarray, str]]:
    tile = self.archive.get(self.zoom, x, y)
    if not tile:
      return []
    count = float(1 << self.zoom)
    origin = np.array([x, y])
    segments = []
    for road in decode_roads(tile):
      if not road.name:
        continue
      points = (road.points + origin) / count
      for start, end in zip(points[:-1], points[1:]):
        segments.append((start, end, road.name))
    return segments
