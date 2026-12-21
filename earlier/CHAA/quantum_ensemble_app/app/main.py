"""
main.py — the ReQAgnIze edge appliance state machine.

    STARTUP ──▶ LOADING ──▶ ACTIVE (all faces tracked independently)

The quantum model and camera start automatically. Run on the Jetson:
python -m app.main (or scripts/run.sh). Press q to quit; press r to enroll.
"""

import os
import sys
import time
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # NVIDIA_App/

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.config import load_config  # noqa: E402
from app.recognition.engine import RecognitionEngine, EngineError  # noqa: E402
from app.liveness.checks import LivenessChecker  # noqa: E402
from app.liveness.landmarks import LandmarkProvider  # noqa: E402
from app.camera import get_camera  # noqa: E402
from app.gpio.io import DeviceIO  # noqa: E402
from app.ui.kiosk import Kiosk  # noqa: E402
from app.metrics.exporter import Metrics  # noqa: E402
from app.events.store import EventStore  # noqa: E402
from app.face_detection import FaceDetector  # noqa: E402


class AppController:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.engine = RecognitionEngine(cfg)
        self.landmarks = LandmarkProvider()
        self.io = DeviceIO(cfg)
        self.kiosk = Kiosk(cfg)
        self.face = FaceDetector(cfg)
        self.metrics = Metrics(cfg)
        self.metrics.start()
        self.events = EventStore(cfg)

        self.phase = "idle"          # idle | loading | active | enroll
        self.cam = None
        self._led_on = False
        self._ready = False
        self._load_error = None
        self.last_frame = None
        self.enroll = None            # in-app registration state
        self._enroll_frame = None
        self._enroll_bbox = None
        self.face_tracks = {}

    # ── startup / shutdown ────────────────────────────────────────────────────
    def _start(self):
        self.phase = "loading"
        self._ready = False
        self._load_error = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            print("Loading quantum recognition models...", flush=True)
            self.engine.load()
            print("Recognition models ready; opening camera...", flush=True)
            self.cam = get_camera(self.cfg)
            self.cam.__enter__()
            self._ready = True
            print("Camera ready; live recognition is active.", flush=True)
            self.metrics.set_model_loaded(True)
            self.metrics.set_users(self.engine.count())
        except Exception as e:  # surfaced on the loading screen
            self._load_error = str(e)
            print(f"Startup failed: {e}", flush=True)

    def _shutdown(self):
        self.phase = "idle"
        self._ready = False
        if self._led_on:
            self.io.set_led(False)
            self._led_on = False
        self.metrics.set_model_loaded(False)
        if self.cam is not None:
            try:
                self.cam.__exit__(None, None, None)
            except Exception:
                pass
            self.cam = None
        for track in self.face_tracks.values():
            track["checker"].reset()
        self.face_tracks.clear()

    # ── helpers ───────────────────────────────────────────────────────────────
    def _detect(self, rgb):
        faces = self.face.detect_faces(rgb)
        return sorted((tuple(map(int, face)) for face in faces),
                      key=lambda f: f[2] * f[3], reverse=True)

    def _recognize(self, rgb, bbox=None):
        try:
            face_image = rgb
            if bbox is not None:
                x, y, w, h = bbox
                face_image = rgb[y:y + h, x:x + w]
            res = self.engine.recognize(face_image, face_cropped=bbox is not None)
        except EngineError as e:
            res = {"allowed": False, "message": str(e)}
        except Exception as e:
            res = {"allowed": False, "message": f"error: {e}"}

        self.metrics.record_result(bool(res.get("allowed")), res.get("latency_sec"))
        self.events.record(user=res.get("user"), allowed=bool(res.get("allowed")),
                           score=res.get("score"), votes=res.get("votes"),
                           liveness="passed", latency=res.get("latency_sec"))
        if res.get("allowed"):
            name = (res.get("metadata") or {}).get("name") or res.get("user") or "User"
            self.io.pulse_relay()
            return {"allowed": True, "label": f"KNOWN: {name}", **res}
        return {"allowed": False, "label": "UNKNOWN", **res}

    # ── in-app registration (enrollment) ──────────────────────────────────────
    def _start_enroll(self):
        self.enroll = {"step": "name", "name": "", "phone": "", "age": "", "shots": []}
        self.phase = "enroll"

    def _enroll_step(self):
        e = self.enroll
        step = e["step"]
        if step in ("name", "phone", "age"):
            hints = {
                "name": "Type name  -  ENTER = next, Esc = cancel",
                "phone": "Phone (optional)  -  ENTER = next, Esc = cancel",
                "age": "Age (optional)  -  ENTER = next, Esc = cancel",
            }
            self.kiosk.show_enroll_field(step, e[step], hints[step])
        elif step == "capture":
            rgb, _ = self.cam.read()
            if rgb is not None:
                self._enroll_frame = rgb
                faces = self._detect(rgb)
                self._enroll_bbox = faces[0] if faces else None
                self.kiosk.show_enroll_capture(rgb, len(e["shots"]), 3, self._enroll_bbox)
        elif step == "saving":
            self.kiosk.show_message("Enrolling...", "please wait")
            self.kiosk.key()
            self._do_enroll()
        elif step == "done":
            r = e.get("result", {})
            self.kiosk.show_message(r.get("title", ""), r.get("sub", ""),
                                    (94, 197, 34) if r.get("ok") else (60, 60, 235))
            if time.time() > e.get("until", 0):
                self.enroll = None
                for track in self.face_tracks.values():
                    track["checker"].reset()
                self.phase = "active"

    def _do_enroll(self):
        e = self.enroll
        try:
            res = self.engine.enroll(
                e["name"].strip(), e["shots"],
                phone=e["phone"].strip() or None,
                age=int(e["age"]) if e["age"].isdigit() else None,
            )
            self.metrics.set_users(self.engine.count())
            e["result"] = {"ok": True, "title": f"Registered {res['name']}",
                           "sub": f"{res['embeddings']} samples stored"}
        except EngineError as ex:
            e["result"] = {"ok": False, "title": "Registration failed", "sub": str(ex)}
        except Exception as ex:
            e["result"] = {"ok": False, "title": "Registration error", "sub": str(ex)}
        e["step"] = "done"
        e["until"] = time.time() + 3.0

    def _handle_enroll_key(self, k):
        if k == 255 or self.enroll is None:
            return
        e = self.enroll
        step = e["step"]
        ENTER, BKSP, ESC = 13, 8, 27
        if k == ESC:
            self.enroll = None
            for track in self.face_tracks.values():
                track["checker"].reset()
            self.phase = "active"
            return
        if step in ("name", "phone", "age"):
            if k in (ENTER, 10):
                if step == "name" and len(e["name"].strip()) >= 2:
                    e["step"] = "phone"
                elif step == "phone":
                    e["step"] = "age"
                elif step == "age":
                    e["step"] = "capture"
                return
            if k in (BKSP, 127):
                e[step] = e[step][:-1]
                return
            if 32 <= k <= 126:
                ch = chr(k)
                if step == "age" and not ch.isdigit():
                    return
                if len(e[step]) < 40:
                    e[step] += ch
            return
        if step == "capture":
            if k == ord(" "):
                if (self._enroll_frame is not None and self._enroll_bbox is not None
                        and len(e["shots"]) < 3):
                    e["shots"].append(self._enroll_frame.copy())
            elif k in (ENTER, 10) and len(e["shots"]) >= 1:
                e["step"] = "saving"

    # ── main loop ─────────────────────────────────────────────────────────────
    def run(self):
        try:
            self._start()
            while True:
                if self.phase == "loading":
                    if self._load_error:
                        self.kiosk.show_loading(f"Load failed: {self._load_error[:36]}")
                    elif self._ready:
                        if not self._led_on:
                            self.io.set_led(True)
                            self._led_on = True
                        for track in self.face_tracks.values():
                            track["checker"].reset()
                        self.phase = "active"
                    else:
                        self.kiosk.show_loading()

                elif self.phase == "active":
                    rgb, depth = self.cam.read()
                    if rgb is not None:
                        self.last_frame = rgb
                        faces = self._detect(rgb)
                        results = []
                        active_tracks = {}
                        for bbox in faces:
                            x, y, w, h = bbox
                            cx, cy = x + w / 2, y + h / 2
                            unmatched = {i: track for i, track in self.face_tracks.items()
                                         if i not in active_tracks}
                            face_id = min(
                                unmatched,
                                key=lambda i: (
                                    (unmatched[i]["center"][0] - cx) ** 2
                                    + (unmatched[i]["center"][1] - cy) ** 2
                                ),
                                default=None,
                            )
                            if face_id is not None:
                                old = unmatched[face_id]
                                old_x, old_y = old["center"]
                                if (cx - old_x) ** 2 + (cy - old_y) ** 2 > max(w, h) ** 2:
                                    face_id = None
                            if face_id is None:
                                face_id = max(self.face_tracks.keys(), default=-1) + 1
                                track = {"checker": LivenessChecker(self.cfg, self.landmarks),
                                         "result": None}
                            else:
                                track = self.face_tracks[face_id]
                            track["center"] = (cx, cy)
                            roi = rgb[y:y + h, x:x + w]
                            face_depth = depth[y:y + h, x:x + w] if depth is not None else None
                            status = track["checker"].process(
                                rgb, depth, (x, y, w, h)
                            )
                            label = None
                            if status["done"]:
                                if status["passed"]:
                                    result = track.get("result")
                                    if result is None or time.time() - result["time"] > 2.0:
                                        result = self._recognize(rgb, bbox)
                                        result["time"] = time.time()
                                        track["result"] = result
                                    label = result["label"]
                                else:
                                    label = "LIVENESS FAILED"
                                    self.metrics.record_liveness_fail()
                                    self.events.record(user=None, allowed=False,
                                                       liveness="liveness_fail")
                            else:
                                label = status["prompt"]
                            results.append({"bbox": bbox, "label": label,
                                            "allowed": bool((track.get("result") or {}).get("allowed"))})
                            active_tracks[face_id] = track
                        self.face_tracks = active_tracks
                        prompt = f"{len(faces)} PERSON{'S' if len(faces) != 1 else ''} DETECTED"
                        self.kiosk.show_active(rgb, prompt, "LIVE", results)

                elif self.phase == "enroll":
                    self._enroll_step()

                k = self.kiosk.key()
                if self.phase == "enroll":
                    # keys are text/capture input here (Esc cancels); don't treat 'q' as quit
                    self._handle_enroll_key(k)
                else:
                    if k == ord("q"):
                        break
                    clicked = self.kiosk.poll_click()
                    if (k == ord("r") or clicked == "register") and self.phase == "active":
                        self._start_enroll()
        finally:
            self._shutdown()
            self.io.cleanup()
            self.events.close()
            self.kiosk.close()


def main():
    cfg = load_config()
    AppController(cfg).run()


if __name__ == "__main__":
    main()
