"""CP210x USB serial alarm controller with sliding-window confirmation and cooldown debounce."""

from __future__ import annotations

from collections import deque
import time
from typing import Deque


class SerialAlarmController:
    """Controls a USB-serial audible-visual alarm with anti-flicker filtering."""

    CMD_ALARM_ON = bytes.fromhex("A0 01 01 A2")
    CMD_ALARM_OFF = bytes.fromhex("A0 01 00 A1")

    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 9600,
        window_size: int = 3,
        min_hits: int = 2,
        cooldown_sec: float = 3.0,
        dry_run: bool = False,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.window: Deque[bool] = deque(maxlen=window_size)
        self.min_hits = min_hits
        self.cooldown_sec = cooldown_sec
        self.dry_run = dry_run
        self._last_trigger_ts = 0.0
        self._serial = None
        self.trigger_history: list[float] = []

        if not dry_run:
            import serial

            self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=0.5)

    def update(self, detected_anomaly: bool, now: float | None = None) -> bool:
        """Record current frame anomaly status and trigger alarm only when sliding window & cooldown pass."""
        ts = time.perf_counter() if now is None else now
        self.window.append(bool(detected_anomaly))

        if sum(1 for flag in self.window if flag) < self.min_hits:
            return False

        if self._last_trigger_ts > 0 and (ts - self._last_trigger_ts) < self.cooldown_sec:
            return False

        self._last_trigger_ts = ts
        self.trigger_history.append(ts)
        self._send_command(self.CMD_ALARM_ON)
        return True

    def stop_alarm(self) -> None:
        self._send_command(self.CMD_ALARM_OFF)

    def _send_command(self, payload: bytes) -> None:
        if self._serial is not None and self._serial.is_open:
            self._serial.write(payload)
            self._serial.flush()

    def close(self) -> None:
        if self._serial is not None:
            try:
                self.stop_alarm()
            finally:
                self._serial.close()
                self._serial = None
