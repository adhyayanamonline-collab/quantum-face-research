"""
io.py — optional status LED and relay through Jetson.GPIO.

This is initially when i started using the jeston,the plan to have button and so,so not required for now
"""

import threading
import time

try:
    import Jetson.GPIO as GPIO
except Exception:  # pragma: no cover - dev machine
    GPIO = None


class DeviceIO:
    def __init__(self, cfg: dict):
        g = cfg.get("gpio", {})
        self.led = int(g.get("status_led_pin", 0))
        self.relay = int(g.get("relay_pin", 0))
        self.relay_pulse = float(g.get("relay_pulse_sec", 1.5))
        self.enabled = bool(g.get("enabled", True)) and GPIO is not None and bool(self.led or self.relay)

        if not self.enabled:
            self.mock = True
            return
        self.mock = False
        GPIO.setmode(GPIO.BOARD)
        if self.led:
            GPIO.setup(self.led, GPIO.OUT, initial=GPIO.LOW)
        if self.relay:
            GPIO.setup(self.relay, GPIO.OUT, initial=GPIO.LOW)

    def set_led(self, on: bool):
        if not self.mock and self.led:
            GPIO.output(self.led, GPIO.HIGH if on else GPIO.LOW)

    def pulse_relay(self):
        """Pulse the door relay (non-blocking)."""
        if self.mock or not self.relay:
            return

        def _pulse():
            GPIO.output(self.relay, GPIO.HIGH)
            time.sleep(self.relay_pulse)
            GPIO.output(self.relay, GPIO.LOW)

        threading.Thread(target=_pulse, daemon=True).start()

    def cleanup(self):
        if not self.mock:
            try:
                GPIO.cleanup()
            except Exception:
                pass
