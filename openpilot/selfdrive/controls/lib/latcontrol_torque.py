import math
import numpy as np
from collections import deque

from openpilot.cereal import log
from opendbc.car.lateral import FRICTION_THRESHOLD, get_friction
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.common.pid import PIDController

# At higher speeds (25+mph) we can assume:
# Lateral acceleration achieved by a specific car correlates to
# torque applied to the steering rack. It does not correlate to
# wheel slip, or to speed.

# This controller applies torque to achieve desired lateral
# accelerations. To compensate for the low speed effects the
# proportional gain is increased at low speeds by the PID controller.
# Additionally, there is friction in the steering wheel that needs
# to be overcome to move it at all, this is compensated for too.

KP = 0.8
KI = 0.15

INTERP_SPEEDS = [1, 1.5, 2.0, 3.0, 5, 7.5, 10, 15, 30]
KP_INTERP = [250, 120, 65, 30, 11.5, 5.5, 3.5, 2.0, KP]
# Pacifica: lower low-speed gains so a bump does not start a wobble.
# Beta used fixed kp=1.0. This keeps the current PID but caps the low end.
KP_INTERP_PACIFICA = [30, 20, 15, 12, 6, 4, 2.5, 1.5, KP]

LP_FILTER_CUTOFF_HZ = 1.2
JERK_LOOKAHEAD_SECONDS = 0.19
JERK_GAIN = 0.3
LAT_ACCEL_REQUEST_BUFFER_SECONDS = 1.0
VERSION = 1

# 25 mph. Below this the stock table climbs from ~3 to 250 and these
# Chrysler racks ping-pong after a wheel correction. 39 mph is where the
# stock EPS floor used to drop lateral; above it the stock gain is fine.
CHRYSLER_LOW_SPEED = 11.2
CHRYSLER_STOCK_SPEED = 17.0

class LatControlTorque(LatControl):
  def __init__(self, CP, CI, dt):
    super().__init__(CP, CI, dt)
    self.chrysler = CP.brand == "chrysler"
    # Pacifica racks ping-pong after a small wheel correction around 25-35 mph.
    # Jeep is fine with the stock Chrysler floor, so only Pacifica gets the higher one.
    fp = str(getattr(CP, "carFingerprint", "") or "")
    self.pacifica = "PACIFICA" in fp
    self.torque_params = CP.lateralTuning.torque.as_builder()
    # Beta low-speed curvature boost. Pacifica only, to match the old controller.
    self.low_speed_x = [0, 10, 20, 30]
    self.low_speed_y = [15, 13, 10, 5]
    self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
    self.lateral_accel_from_torque = CI.lateral_accel_from_torque()
    kp_table = KP_INTERP_PACIFICA if self.pacifica else KP_INTERP
    self.pid = PIDController([INTERP_SPEEDS, kp_table], KI, rate=1/self.dt)
    self.update_limits()
    self.steering_angle_deadzone_deg = self.torque_params.steeringAngleDeadzoneDeg
    self.lat_accel_request_buffer_len = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / self.dt)
    self.lat_accel_request_buffer = deque([0.] * self.lat_accel_request_buffer_len , maxlen=self.lat_accel_request_buffer_len)
    self.lookahead_frames = int(JERK_LOOKAHEAD_SECONDS / self.dt)
    self.jerk_filter = FirstOrderFilter(0.0, 1 / (2 * np.pi * LP_FILTER_CUTOFF_HZ), self.dt)

  def update_torque_parameters(self, latAccelFactor, latAccelOffset, friction):
    self.torque_params.latAccelFactor = latAccelFactor
    self.torque_params.latAccelOffset = latAccelOffset
    self.torque_params.friction = friction
    self.update_limits()

  def update_limits(self):
    self.pid.set_limits(self.lateral_accel_from_torque(self.steer_max, self.torque_params),
                        self.lateral_accel_from_torque(-self.steer_max, self.torque_params))

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay):
    pid_log = log.ControlsState.LateralTorqueState.new_message()
    pid_log.version = VERSION
    # Pacifica: use the beta control law. No delay, low-speed curvature boost.
    if self.pacifica:
      return self._update_beta(active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, pid_log)
    measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
    measurement = measured_curvature * CS.vEgo ** 2
    future_desired_lateral_accel = desired_curvature * CS.vEgo ** 2
    self.lat_accel_request_buffer.append(future_desired_lateral_accel)

    roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
    curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
    lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

    delay_frames = int(np.clip(lat_delay / self.dt + 1, 1, self.lat_accel_request_buffer_len))
    # City, under 45 mph. The 0.2 s delay was still steering the old bend
    # after the turn ended. Highway keeps the delay.
    city = self.chrysler and CS.vEgo < 20.0
    expected_lateral_accel = future_desired_lateral_accel if city else self.lat_accel_request_buffer[-delay_frames]
    setpoint = expected_lateral_accel
    error = setpoint - measurement

    lookahead_idx = int(np.clip(-delay_frames + self.lookahead_frames, -self.lat_accel_request_buffer_len+1, -2))
    raw_lateral_jerk = (self.lat_accel_request_buffer[lookahead_idx+1] - self.lat_accel_request_buffer[lookahead_idx-1]) / (2 * self.dt)
    desired_lateral_jerk = self.jerk_filter.update(raw_lateral_jerk)
    gravity_adjusted_future_lateral_accel = future_desired_lateral_accel - roll_compensation
    ff = gravity_adjusted_future_lateral_accel
    # latAccelOffset corrects roll compensation bias from device roll misalignment relative to car roll
    ff -= self.torque_params.latAccelOffset
    # The 0.19 s jerk preview was carrying the wheel past the line in the city.
    friction_error = error if city else error + JERK_GAIN * desired_lateral_jerk
    ff += get_friction(friction_error, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)

    if not active:
      output_torque = 0.0
      pid_log.active = False
    else:
      # do error correction in lateral acceleration space, convert at end to handle non-linear torque responses correctly
      pid_log.error = float(error)

      freeze_integrator = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
      # Jeep, Pacifica, Durango, and Ram. Under 39 mph, use at least the 25 mph
      # gain. The old floor of 11 mph (gain ~11) still swung past center.
      if self.chrysler and CS.vEgo < CHRYSLER_STOCK_SPEED:
        # Jeep keeps the original 25 mph floor.
        pid_speed = max(CS.vEgo, CHRYSLER_LOW_SPEED)
      else:
        pid_speed = CS.vEgo
      output_lataccel = self.pid.update(pid_log.error, speed=pid_speed, feedforward=ff, freeze_integrator=freeze_integrator)
      output_torque = self.torque_from_lateral_accel(output_lataccel, self.torque_params)

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.d = float(self.pid.d)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(-output_torque) # TODO: log lat accel?
      pid_log.actualLateralAccel = float(measurement)
      pid_log.desiredLateralAccel = float(setpoint)
      pid_log.desiredLateralJerk = float(desired_lateral_jerk)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log

  def _update_beta(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, pid_log):
    """Beta lateral controller. No delay buffer, low-speed curvature boost."""
    if not active:
      if hasattr(self, "_pac_out"):
        self._pac_out.x = 0.0
      if hasattr(self, "_pid_beta"):
        self._pid_beta.reset()
      self._tug_left = 0
      return 0.0, 0.0, pid_log
    actual_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
    roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
    curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
    desired_lateral_accel = desired_curvature * CS.vEgo ** 2
    actual_lateral_accel = actual_curvature * CS.vEgo ** 2
    lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2
    low_speed_factor = float(np.interp(CS.vEgo, self.low_speed_x, self.low_speed_y)) ** 2
    # The new model curvature is noisier than the beta model. Full boost
    # turns that noise into a tug the Pacifica rack answers with a wobble.
    # 27 mph was already calm. Hold that same cut from 20 mph so 22 mph
    # does not sit above it and keep hunting.
    low_speed_factor *= float(np.interp(CS.vEgo, [7.0, 9.0, 12.0, 18.0], [1.0, 0.45, 0.45, 0.35]))
    setpoint = desired_lateral_accel + low_speed_factor * desired_curvature
    measurement = actual_lateral_accel + low_speed_factor * actual_curvature
    gravity_adjusted = desired_lateral_accel - roll_compensation
    # Beta conversion: lateral accel / latAccelFactor. Limits are steer_max.
    factor = float(self.torque_params.latAccelFactor) or 1.0
    torque_from_setpoint = setpoint / factor
    torque_from_measurement = measurement / factor
    pid_log.error = float(torque_from_setpoint - torque_from_measurement)
    ff = gravity_adjusted / factor
    # Friction is a sign flip of about 0.14 torque. At 20-25 mph that was
    # still bigger than the P term. Hold the 27 mph cut from 20 mph up.
    fric_scale = float(np.interp(CS.vEgo, [8.0, 9.0, 12.0, 20.0], [1.0, 0.2, 0.2, 0.35]))
    ff += fric_scale * get_friction(desired_lateral_accel - actual_lateral_accel, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)
    freeze = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
    # Use a beta-style PID with steer_max limits so ACC does not fault.
    if not hasattr(self, "_pid_beta"):
      from openpilot.common.pid import PIDController
      self._pid_beta = PIDController(1.0, 0.3, pos_limit=self.steer_max, neg_limit=-self.steer_max)
    output_torque = self._pid_beta.update(pid_log.error, speed=CS.vEgo, feedforward=ff, freeze_integrator=freeze)
    # Oppose wheel speed in the band where a tug turns into a ~3 Hz wobble.
    if 8.0 < CS.vEgo < 20.0:
      output_torque -= float(np.clip(float(CS.steeringRateDeg) * 0.0016, -0.2, 0.2))
    if not hasattr(self, "_pac_out"):
      self._pac_out = FirstOrderFilter(0.0, 0.05, self.dt)
    output_torque = float(np.clip(self._pac_out.update(output_torque), -self.steer_max, self.steer_max))
    # Hand jerk under 46 mph. Driver torque starts it, so a bump does not.
    # 40 to 45 was the only band left, just past the old 40 mph cutoff.
    # Stay off while they hold the wheel, then until it is still, up to 1 s.
    if CS.vEgo < 20.6 and CS.steeringPressed:
      self._tug_left = int(round(1.0 / self.dt))
    elif getattr(self, "_tug_left", 0) > 0:
      if abs(float(CS.steeringRateDeg)) < 5.0:
        self._tug_left = 0
      else:
        self._tug_left -= 1
    if getattr(self, "_tug_left", 0) > 0:
      output_torque = 0.0
      self._pid_beta.reset()
      self._pac_out.x = 0.0
    pid_log.active = True
    pid_log.p = float(self._pid_beta.p)
    pid_log.i = float(self._pid_beta.i)
    pid_log.d = float(self._pid_beta.d)
    pid_log.f = float(self._pid_beta.f)
    pid_log.output = float(-output_torque)
    pid_log.actualLateralAccel = float(actual_lateral_accel)
    pid_log.desiredLateralAccel = float(desired_lateral_accel)
    pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))
    return -output_torque, 0.0, pid_log
