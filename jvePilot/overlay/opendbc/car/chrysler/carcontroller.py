from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, structs
from opendbc.car.lateral import apply_meas_steer_torque_limits
from opendbc.car.chrysler import chryslercan
from opendbc.car.chrysler.values import CAR, RAM_CARS, CarControllerParams
from opendbc.car.interfaces import CarControllerBase

GearShifter = structs.CarState.GearShifter

# Same Chrysler brake message. Ram is not included.
_BRAKE_HOLD_CARS = {
  CAR.JEEP_GRAND_CHEROKEE,
  CAR.JEEP_GRAND_CHEROKEE_2019,
  CAR.CHRYSLER_PACIFICA_2018,
  CAR.CHRYSLER_PACIFICA_2018_HYBRID,
  CAR.CHRYSLER_PACIFICA_2019_HYBRID,
  CAR.CHRYSLER_PACIFICA_2020,
}

# Beta Jeep ramp: 6 counts, every frame, under 45 mph. Highway keeps the stock rate.
_JEEP_RAMP = {
  CAR.JEEP_GRAND_CHEROKEE,
  CAR.JEEP_GRAND_CHEROKEE_2019,
  CAR.CHRYSLER_PACIFICA_2018,
  CAR.CHRYSLER_PACIFICA_2018_HYBRID,
  CAR.CHRYSLER_PACIFICA_2019_HYBRID,
  CAR.CHRYSLER_PACIFICA_2020,
}

# Pacifica EPS blocks LKAS under 39. The white panda only lies about speed
# when it sees the active bit. Force that bit under 39 so always-on steers
# without a set speed, same as the Jeep.
_PACIFICA = {
  CAR.CHRYSLER_PACIFICA_2018,
  CAR.CHRYSLER_PACIFICA_2018_HYBRID,
  CAR.CHRYSLER_PACIFICA_2019_HYBRID,
  CAR.CHRYSLER_PACIFICA_2020,
}
JVE_PACIFICA_LIE_SPEED = 17.5  # m/s, 39 mph
# Chrysler reports Drive as low. Accept both.
_DRIVE_GEARS = (GearShifter.drive, GearShifter.low)

JVE_CITY_SPEED = 20.0

# 2 mph. Below this, LKAS stays off so the wheel is light while creeping.
JVE_CRAWL_SPEED = 2.0 * 0.44704
# Parking-lot turn: under 8 mph with the wheel already well off center.
JVE_PARK_SPEED = 8.0 * 0.44704
JVE_PARK_ANGLE = 45.0
JVE_HARD_ANGLE = 180.0
# First 5 seconds at 100 Hz. Same window the beta used to tap ACC On.
JVE_ACC_ON_FRAMES = 500
# EPS faults if the control bit rises the same frame torque appears.
JVE_BIT_DELAY = 70
JVE_CURVE_MIN_SPEED = 5.0
JVE_CURVE_MAX_DROP = 8.9   # m/s, 20 mph under current speed
JVE_CURVE_TAP_GAP = 0.6    # s, one tap is 1 mph. Faster is a held button, which is 5 mph.


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.apply_torque_last = 0

    self.hud_count = 0
    self.next_lkas_control_change = 0
    self.lkas_control_bit_prev = False
    self.last_button_frame = 0
    self._acc_on_start = True
    try:
      from openpilot.common.params import Params
      self._acc_on_start = bool(Params().get("AccOnStart", return_default=True))
      self._long_on = bool(Params().get_bool("AlphaLongitudinalEnabled"))
    except Exception:
      self._acc_on_start = True
      self._long_on = False
    # Long on: do not auto-enable ACC. The comma owns the speed.
    if self._long_on:
      self._acc_on_start = False
    self.auto_enable_acc = self._acc_on_start
    self._cal_sm = None
    self._cal_status = None
    self._cal_failed = False

    self.packer = CANPacker(dbc_names[Bus.pt])
    self.params = CarControllerParams(CP)
    self._steer_step = self.params.STEER_STEP
    self._steer_up = self.params.STEER_DELTA_UP
    self._steer_down = self.params.STEER_DELTA_DOWN
    self.brake_hold_decel = 0.0
    self.last_das_3_counter = -1
    self._brake_hold_on = False
    self._bh_params = None
    self._curve_on = False
    self._curve_checks = 0
    self._curve_target = None
    self._user_set = None
    self._curve_tap_frame = -1000
    self._prev_up = False
    self._prev_down = False
    self._lkas_params = None
    self._lkas_disabled = False
    self._lkas_button_prev = False
    self._acc_on_until = JVE_ACC_ON_FRAMES

  def _calibration_done(self):
    """LKAS stays off only while 1.0 reports the camera is not calibrated."""
    if self._cal_failed:
      return True
    if self._cal_sm is None:
      try:
        from openpilot.cereal import log
        import openpilot.cereal.messaging as messaging
        self._cal_status = log.ExtrinsicsCalibration.Status.calibrated
        self._cal_sm = messaging.SubMaster(['extrinsicsCalibration'])
      except Exception:
        self._cal_failed = True
        return True
    try:
      self._cal_sm.update(0)
      if self._cal_sm.seen['extrinsicsCalibration']:
        return self._cal_sm['extrinsicsCalibration'].calStatus == self._cal_status
    except Exception:
      self._cal_failed = True
      return True
    return True

  def _pacifica_under_39(self, CS):
    """Pacifica only. Under 39 the white panda must see the active bit
    or the EPS rejects torque. Force it even when ACC is not set."""
    if self.CP.carFingerprint not in _PACIFICA:
      return False
    if CS.out.vEgo >= JVE_PACIFICA_LIE_SPEED:
      return False
    if CS.out.gearShifter not in _DRIVE_GEARS:
      return False
    return True

  def _has_white_panda(self):
    """White Panda is spliced into the steering harness. It sends 0x4FF. It is not a USB device."""
    if getattr(self, "_wp_seen", False):
      return True
    if getattr(self, "_wp_frame", -1) == self.frame:
      return False
    self._wp_frame = self.frame
    try:
      if getattr(self, "_wp_sm", None) is None:
        import openpilot.cereal.messaging as messaging
        self._wp_sm = messaging.SubMaster(["can"])
      self._wp_sm.update(0)
      if self._wp_sm.seen["can"]:
        for msg in self._wp_sm["can"]:
          if msg.address == 0x4FF:
            self._wp_seen = True
            return True
    except Exception:
      return False
    return False

  def _read_curve(self):
    try:
      self._curve_checks += 1
      if self._curve_checks % 20 != 1 and self._curve_target is not None:
        return
      from openpilot.common.params import Params
      if not hasattr(self, "_curve_params"):
        self._curve_params = Params()
      self._curve_on = self._curve_params.get_bool("CurveSlow")
      raw = self._curve_params.get("CurveTarget")
      self._curve_target = float(raw) if raw not in (None, b"", "") else None
    except Exception:
      self._curve_on = False
      self._curve_target = None

  def _track_set_buttons(self, CS):
    """Remember a finger on the set buttons so curve slow does not fight it."""
    self._prev_up = bool(getattr(CS, "acc_set_up", False))
    self._prev_down = bool(getattr(CS, "acc_set_down", False))

  def _steer_switch(self, CS):
    """Dash LKAS button toggles comma steering and ACC, and is remembered.
    Long on: ACC stays off, but steering stays on. The comma sends the torque."""
    try:
      if self._lkas_params is None:
        from openpilot.common.params import Params
        self._lkas_params = Params()
        if self._long_on:
          self._lkas_disabled = False
          self.auto_enable_acc = False
        else:
          self._lkas_disabled = bool(self._lkas_params.get_bool("LkasDisabled"))
          if self._lkas_disabled:
            self.auto_enable_acc = False
      if self._long_on:
        self._lkas_disabled = False
        self.auto_enable_acc = False
        return
      pressed = bool(getattr(CS, "lkas_button", False))
      if pressed and not self._lkas_button_prev:
        self._lkas_disabled = not self._lkas_disabled
        self._lkas_params.put_bool("LkasDisabled", self._lkas_disabled)
        self.auto_enable_acc = self._acc_on_start and not self._lkas_disabled
        if self.auto_enable_acc:
          self._acc_on_until = self.frame + JVE_ACC_ON_FRAMES
      self._lkas_button_prev = pressed
    except Exception:
      pass

  def update(self, CC, CS, now_nanos):
    can_sends = []
    self._track_set_buttons(CS)
    self._steer_switch(CS)

    relax = self._relax_wheel(CS)
    # latActive is what actually carries the path torque. The control bit alone
    # only makes this EPS stiff, which is the heavy wheel that does not follow.
    # Long on: also steer over ~4 mph in Drive without Set, same idea as chill.
    lat = bool(CC.latActive) and self._calibration_done() and not relax and not self._lkas_disabled
    if self._long_on and not self._lkas_disabled and self._calibration_done() and not relax:
      try:
        in_drive = CS.out.gearShifter in _DRIVE_GEARS
        if in_drive and CS.out.vEgo > 1.8:
          lat = True
      except Exception:
        pass
    # Pacifica under 39: keep the white panda lying so always-on steers
    # without a set speed. Same idea as the Jeep, which has no 39 block.
    wp_active = lat or (not self._lkas_disabled and self._pacifica_under_39(CS) and self._has_white_panda() and self._calibration_done() and not relax)

    # Comma long: planner owns the speed. Send brake or engine torque on DAS_3
    # so the Jeep both slows for a stop and accelerates when the planner wants to go.
    # Also keep ACC_ACTIVE set so the panda does not drop controlsAllowed.
    if self._long_on and getattr(CS, "das_3", None) and getattr(CS, "long_enabled", False):
      try:
        a_target = float(CC.actuators.accel) if CC.longActive else 0.0
        stopping = CC.actuators.longControlState == 2 if CC.longActive else False
        # Jeep still shows ~0.1 mph when stopped. Treat that as stopped so the brake holds.
        stopped = CS.out.standstill or CS.out.vEgo < 0.5
        stop_req = stopping or (stopped and a_target <= 0)
        go_req = stopped and not stop_req

        if stop_req or a_target < -0.25:
          brake = a_target if CC.longActive else -0.5
          if stopped:
            brake = min(-2.0, brake)
          torque = None
          torque_req = False
        else:
          brake = None
          # Beta: coast, gas with drag/pitch, smooth brake, downshift if stuck.
          try:
            mass = float(self.CP.mass)
            gear = max(1, int(getattr(CS, "transmission_gear", 1)))
            ratios = getattr(self.CP, "gearRatios", [4.7, 2.8, 1.9, 1.4, 1.0, 0.8, 0.7, 0.6])
            axle = float(getattr(self.CP, "axleRatio", 3.25))
            final = ratios[min(gear - 1, len(ratios) - 1)] * axle
            rpm = max(600.0, float(getattr(CS, "gasRpm", 1000)))
            set_ms = getattr(CS, "_long_set_speed", CS.out.vEgo)
            gap = set_ms - CS.out.vEgo
            pitch = CC.orientationNED[1] if len(CC.orientationNED) > 1 else 0.0
            hybrid = self.CP.carFingerprint in (CAR.CHRYSLER_PACIFICA_2018_HYBRID, CAR.CHRYSLER_PACIFICA_2019_HYBRID) if hasattr(CAR, "CHRYSLER_PACIFICA_2018_HYBRID") else False
            if abs(gap) < 0.894:
              self._torq_adj = max(0.0, getattr(self, "_torq_adj", 0.0) - 0.35)
              self._prev_torque = getattr(self, "_prev_torque", 0.0) * 0.9
              torque = self._prev_torque if self._prev_torque > 5 else None
              torque_req = torque is not None
              brake = None
              self._max_gear = None
            elif a_target < -0.2:
              # Smooth brake ramp like beta.
              target_brk = max(-3.5, round(a_target, 2))
              last = getattr(self, "_last_brake", 0.0)
              if last > target_brk:
                brake = max(target_brk, last - 0.06)
              else:
                brake = min(target_brk, last + 0.06)
              self._last_brake = brake
              torque = None
              torque_req = False
              self._torq_adj = 0.0
              self._prev_torque = 0.0
              self._max_gear = None
            else:
              # Drag with pitch, then torque.
              drag = 0.5 * 1.208 * 1.225 * (CS.out.vEgo ** 2)
              if CS.out.vEgo < 2.235:
                drag += (46.31 / 5500.0) * mass * 9.81
              drag += mass * 9.81 * pitch
              force = mass * max(0.05, a_target) + drag
              if hybrid:
                raw = force * 0.36
              else:
                axle_rpm = rpm / final if final > 0 else 100.0
                raw = (force * max(CS.out.vEgo, 2.0)) / axle_rpm
              t_min = float(getattr(CS, "torqMin", 10)) + 1
              t_max = max(t_min + 40, float(getattr(CS, "torqMax", 250)))
              under = a_target - CS.out.aEgo
              adj = getattr(self, "_torq_adj", 0.0)
              frames = getattr(self, "_under_frames", 0)
              if under > 0.3 and gap > 1.5:
                adj = min(t_max * 0.3, adj + under)
                frames += 1
              else:
                adj = max(0.0, adj - 0.35)
                frames = 0
              self._torq_adj = adj
              self._under_frames = frames
              raw = max(t_min, min(t_max, raw + adj))
              # Downshift if stuck accelerating in a high gear.
              if frames > 200 and gear > 3 and rpm < 4500 and raw > t_max * 0.95:
                self._max_gear = gear - 1
              else:
                self._max_gear = None
              prev = getattr(self, "_prev_torque", raw)
              torque = prev * 0.85 + raw * 0.15
              self._prev_torque = torque
              torque_req = True
              brake = None
              self._last_brake = 0.0
          except Exception:
            torque = 40.0
            torque_req = True
            brake = None
            self._max_gear = None

        can_sends.append(chryslercan.das_3_command(
          self.packer, 2, go_req, torque_req, torque, getattr(self, "_max_gear", None),
          stop_req, brake, brake is not None, CS.das_3))
      except Exception:
        pass

    # cruise buttons. Not gated on calibration, so ACC still comes on at start.
    if (self.frame - self.last_button_frame) * DT_CTRL > 0.05:
      das_bus = 2 if self.CP.carFingerprint in RAM_CARS else 0

      # Long on: the comma owns the speed. Never cancel ACC or LKAS on start.
      if self._long_on:
        pass
      elif self._lkas_disabled and (CS.out.cruiseState.available or CS.out.cruiseState.enabled):
        self.last_button_frame = self.frame
        can_sends.append(chryslercan.create_cruise_buttons(self.packer, CS.button_counter + 1, das_bus, cancel=True))

      elif CC.cruiseControl.cancel and not self._long_on:
        self.last_button_frame = self.frame
        can_sends.append(chryslercan.create_cruise_buttons(self.packer, CS.button_counter + 1, das_bus, cancel=True))

      elif (not self._lkas_disabled and CC.cruiseControl.resume
            and (CS.out.standstill or getattr(CS, "brake_hold", False) or getattr(CS, "_hold_release", False))):
        self.last_button_frame = self.frame
        can_sends.append(chryslercan.create_cruise_buttons(self.packer, CS.button_counter + 1, das_bus, resume=True))

      elif self.auto_enable_acc and not self._long_on and not self._lkas_disabled and self.frame < self._acc_on_until and not CS.out.cruiseState.available:
        self.last_button_frame = self.frame
        can_sends.append(chryslercan.create_cruise_buttons(self.packer, CS.button_counter + 1, das_bus, acc_on=True))
      elif CS.out.cruiseState.available:
        self.auto_enable_acc = False
        try:
          self._read_curve()
          user_busy = self._prev_up or self._prev_down
          burst = getattr(self, "_curve_burst", 0)
          tap_ready = (self.frame - self._curve_tap_frame) * DT_CTRL >= JVE_CURVE_TAP_GAP
          if burst > 0:
            self._curve_burst = burst - 1
            self.last_button_frame = self.frame
            can_sends.append(chryslercan.create_cruise_buttons(
              self.packer, CS.button_counter + 1, das_bus,
              decel=self._curve_burst_down, accel=not self._curve_burst_down))
          elif (self._curve_on and not user_busy and tap_ready
                and CS.out.cruiseState.enabled and CS.out.vEgo > JVE_CURVE_MIN_SPEED):
            set_speed = float(CS.out.cruiseState.speed)
            target = self._curve_target
            # Never ask for more than 20 mph under current speed. The Jeep
            # slows by the set speed, not by a brake command.
            if target is not None:
              target = max(target, CS.out.vEgo - JVE_CURVE_MAX_DROP)
            down = None
            if target is not None and target < set_speed - 0.4:
              if self._user_set is None or set_speed > self._user_set:
                self._user_set = set_speed
              down = True
            elif self._user_set is not None and set_speed < self._user_set - 0.4 and (target is None or target >= set_speed):
              down = False
            elif self._user_set is not None and abs(set_speed - self._user_set) < 0.5:
              self._user_set = None
            if down is not None:
              # Three frames is a tap (1 mph). A longer hold is the stock 5 mph step.
              self._curve_burst = 2
              self._curve_burst_down = down
              self._curve_tap_frame = self.frame
              self.last_button_frame = self.frame
              can_sends.append(chryslercan.create_cruise_buttons(
                self.packer, CS.button_counter + 1, das_bus, decel=down, accel=not down))
        except Exception:
          pass

    # HUD alerts. Green only while the bit is really commanding.
    if self.frame % 25 == 0:
      if CS.lkas_car_model != -1:
        lat_available = lat and CS.out.gearShifter in _DRIVE_GEARS
        cruise_available = bool(CS.out.cruiseState.available)
        # Long on: show green only while actually steering in Drive, same as chill.
        hud_active = lat and self.lkas_control_bit_prev
        can_sends.append(chryslercan.create_lkas_hud(
          self.packer, self.CP, hud_active, CC.hudControl.visualAlert,
          self.hud_count, CS.lkas_car_model, CS.auto_high_beam,
          lat_available, cruise_available))
        self.hud_count += 1

    if self.frame % 10 == 0 and self.CP.carFingerprint not in RAM_CARS:
      try:
        heart = chryslercan.create_lkas_heartbit(self.packer, False if self._long_on else self._lkas_disabled, getattr(CS, "lkas_heartbit", None))
        if heart is not None:
          can_sends.append(heart)
      except Exception:
        pass

    # steering. Same shape as the beta: bit follows lat, torque only with the bit,
    # White Panda control bit on every frame, active bit only while steering.
    if self.CP.carFingerprint in _JEEP_RAMP and CS.out.vEgo < JVE_CITY_SPEED:
      self.params.STEER_STEP = 1
      self.params.STEER_DELTA_UP = 6
      self.params.STEER_DELTA_DOWN = 6
    else:
      self.params.STEER_STEP = self._steer_step
      self.params.STEER_DELTA_UP = self._steer_up
      self.params.STEER_DELTA_DOWN = self._steer_down
    if self.frame % self.params.STEER_STEP == 0:
      lkas_control_bit = lat
      if lkas_control_bit and not self.lkas_control_bit_prev:
        if self.next_lkas_control_change == 0:
          self.next_lkas_control_change = self.frame + JVE_BIT_DELAY
      else:
        if not lkas_control_bit:
          self.next_lkas_control_change = 0
      if lkas_control_bit and self.frame < self.next_lkas_control_change:
        lkas_control_bit = False
      self.lkas_control_bit_prev = lkas_control_bit

      apply_torque = 0
      if lat and lkas_control_bit:
        new_torque = int(round(CC.actuators.torque * self.params.STEER_MAX))
        apply_torque = apply_meas_steer_torque_limits(new_torque, self.apply_torque_last, CS.out.steeringTorqueEps, self.params)
      self.apply_torque_last = apply_torque

      lkas_msg = chryslercan.create_lkas_command(self.packer, self.CP, int(apply_torque), lkas_control_bit)
      # White Panda bits only when one is connected. A Pacifica faults without it.
      if self._has_white_panda():
        can_sends.append(chryslercan.apply_white_panda_bits(lkas_msg, wp_active))
      else:
        can_sends.append(lkas_msg)

    # Brake hold is off unless the Developer switch is on. A failure here
    # must not change the steering command above.
    try:
      self._brake_hold(CC, CS, can_sends)
    except Exception:
      pass

    self.frame += 1

    new_actuators = CC.actuators.as_builder()
    new_actuators.torque = self.apply_torque_last / self.params.STEER_MAX
    new_actuators.torqueOutputCan = self.apply_torque_last

    return new_actuators, can_sends

  def _relax_wheel(self, CS):
    """Wheel stays light in park, reverse, neutral, belt off, and a slow parking turn."""
    gear = CS.out.gearShifter
    if gear in (GearShifter.park, GearShifter.reverse, GearShifter.neutral):
      return True
    if bool(CS.out.seatbeltUnlatched) or bool(CS.out.standstill):
      return True
    angle = abs(CS.out.steeringAngleDeg)
    if angle > JVE_HARD_ANGLE:
      return True
    if CS.out.vEgo < JVE_CRAWL_SPEED:
      return True
    if CS.out.vEgo < JVE_PARK_SPEED and angle > JVE_PARK_ANGLE:
      return True
    return False

  def _brake_hold_enabled(self):
    if self.CP.carFingerprint not in _BRAKE_HOLD_CARS:
      return False
    if self._bh_params is None or self.frame % 50 == 0:
      from openpilot.common.params import Params
      if self._bh_params is None:
        self._bh_params = Params()
      self._brake_hold_on = self._bh_params.get_bool("BrakeHold")
    return self._brake_hold_on

  def _brake_hold(self, CC, CS, can_sends):
    """Beta hold. Car state latches it and keeps cruise shown as on. This only
    sends the Jeep's own brake value after the Jeep has let go."""
    if not self._brake_hold_enabled():
      CS.brake_hold = False
      return
    das = CS.das_3
    if not das or "COUNTER" not in das:
      return
    changed = das["COUNTER"] != self.last_das_3_counter
    self.last_das_3_counter = das["COUNTER"]

    stopped = CS.out.vEgo < 0.5 or bool(CS.out.cruiseState.standstill)
    if (not CS.brake_hold and CS.cruise_active_actual and CS.forward_gear
        and not CS.out.gasPressed and not CS.out.brakePressed and stopped):
      CS.brake_hold = True

    if CS.brake_hold and (
      CS.out.vEgo > 1.0
      or CC.cruiseControl.cancel or bool(getattr(CS, "acc_cancel", False))
      or CS.out.gasPressed or CS.out.brakePressed or not CS.forward_gear
    ):
      CS.brake_hold = False
      CS._hold_release = False
      return

    # The planner sets resume when the lead pulls away. Hold the brakes until
    # that has been true briefly, then let go and press the Jeep's resume.
    if CS.brake_hold and CC.cruiseControl.resume and not CS.cruise_active_actual:
      self._resume_frames = getattr(self, "_resume_frames", 0) + 1
    elif not getattr(CS, "_hold_release", False):
      self._resume_frames = 0

    if getattr(CS, "_hold_release", False):
      if CS.cruise_active_actual or CS.out.gasPressed or CS.out.brakePressed or CS.out.vEgo > 1.0:
        CS._hold_release = False
        CS.brake_hold = False
        CS._stop_seen = False
      return

    if getattr(self, "_resume_frames", 0) >= 20 and CS.brake_hold and not CS.cruise_active_actual:
      CS._hold_release = True
      CS.brake_hold = False
      CS._stop_seen = False
      return

    if not CS.brake_hold:
      return
    if CS.cruise_active_actual:
      self.brake_hold_decel = min(self.brake_hold_decel, das.get("ACC_DECEL", 0.0)) if CS.out.standstill else -2.0
    else:
      can_sends.append(chryslercan.das_3_command(
        self.packer, 2 if changed else 3, False, False, None, 2, False,
        self.brake_hold_decel, False, das))
