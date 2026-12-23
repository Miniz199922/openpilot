"""Current road name from the saved street file. Blank until that area has been downloaded."""
import threading
import time

ZOOM = 15
_name = ""
_next = ""
_size = 42
_candidate = ""
_lock = threading.Lock()
_started = False


def road_name() -> str:
  with _lock:
    return _name


def next_road() -> str:
  with _lock:
    return _next


def road_text_size() -> int:
  with _lock:
    return _size


def start_road_names() -> None:
  global _started
  if _started:
    return
  _started = True
  threading.Thread(target=_loop, name="road_name", daemon=True).start()


def _loop() -> None:
  global _name, _next, _size, _candidate
  from openpilot.selfdrive.navigation.helpers import latest_gps_source
  from openpilot.selfdrive.ui.ui_state import ui_state

  params = None
  while True:
    try:
      if params is None:
        from openpilot.common.params import Params
        params = Params()
      if not params.get_bool("StreetNames"):
        with _lock:
          _name = ""
          _next = ""
          _candidate = ""
          _size = _read_size(params)
        time.sleep(1)
        continue
      source = latest_gps_source(ui_state.sm)
      if source is None:
        with _lock:
          _name = ""
          _next = ""
          _candidate = ""
          _size = _read_size(params)
        time.sleep(1)
        continue
      gps = ui_state.sm[source]
      from openpilot.selfdrive.navigation.street_cache import nearest_name, next_name
      # Saved file only. Asking the comma map while driving can freeze the camera.
      found = nearest_name(float(gps.longitude), float(gps.latitude))
      speed = float(gps.speed)
      # Bearing is unreliable while creeping, and that first guess is the street
      # you are already on. Keep the last next street through a stop.
      looked = ""
      if found and speed >= 3.0:
        looked = next_name(float(gps.longitude), float(gps.latitude), float(gps.bearingDeg), found, speed)
      with _lock:
        _name = found or ""
        _size = _read_size(params)
        if not found:
          _next = ""
          _candidate = ""
        elif looked and looked != found:
          if looked == _candidate:
            _next = looked
          _candidate = looked
        elif speed >= 3.0:
          # Moving, and nothing different is ahead. Drop a stale second name.
          _next = ""
          _candidate = ""
        elif _next == found:
          _next = ""
          _candidate = ""
        else:
          _candidate = ""
    except Exception:
      with _lock:
        _name = ""
        _next = ""
    time.sleep(1)


def _read_size(params) -> int:
  try:
    size = int(params.get("StreetNameSize", return_default=True))
  except (TypeError, ValueError):
    size = 42
  return min(78, max(30, size))
