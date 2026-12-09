"""
scrcpy_touch.py - Inject taps and swipes through a persistent scrcpy server.

Why this exists
---------------
Every `input swipe` the bot sends starts Android's `input` tool, a Java
program; on the Galaxy A21 that costs ~55-60 ms before the finger even goes
down (measured 2026-12-06). The scrcpy server (vendored, Apache-2.0) runs once
per session with only its control channel enabled, and injects each touch from
a 32-byte socket message, so a gesture starts within a few milliseconds.

The gesture shapes copy `input swipe`: a tap is DOWN, hold, UP at one point;
a swipe is DOWN, evenly interpolated MOVEs over the duration, UP at the end.

Control message (scrcpy v5.0.1 ControlMessageReader, big-endian, 32 bytes):
    u8  type = 2 (inject touch)     u8  action (0 down, 1 up, 2 move)
    i64 pointer id                  i32 x, i32 y
    u16 screen width, u16 height    u16 pressure (0xffff = 1.0)
    i32 action button               i32 buttons
With video disabled the server injects the raw x/y on display 0.
"""

import collections
import itertools
import os
import socket
import struct
import subprocess
import threading
import time

_INSTANCE_SEQ = itertools.count(1)

VERSION = "5.0.1"
_JAR = os.environ.get(
    "SCRCPY_SERVER_JAR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "vendor", "scrcpy", f"scrcpy-server-v{VERSION}.jar"),
)
_REMOTE_JAR = "/data/local/tmp/scrcpy-server-bot.jar"

TYPE_INJECT_TOUCH = 2
ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2
POINTER_ID_FINGER = -2          # scrcpy's POINTER_ID_GENERIC_FINGER
MOVE_INTERVAL_S = 0.010         # one MOVE per 10 ms during a swipe
END_HOLD_S = 0.018              # brief settle at target before finger lift


class ScrcpyTouchError(RuntimeError):
    pass


def touch_message(action, x, y, width, height, pressure=1.0):
    """Encode one inject-touch control message."""
    return struct.pack(
        ">BBqiiHHHii", TYPE_INJECT_TOUCH, action, POINTER_ID_FINGER,
        int(round(x)), int(round(y)), width, height,
        int(round(max(0.0, min(1.0, pressure)) * 0xFFFF)), 0, 0,
    )


def swipe_points(x1, y1, x2, y2, duration_s, interval_s=MOVE_INTERVAL_S):
    """(delay_from_down_s, x, y) for each MOVE, ending exactly at (x2, y2)."""
    steps = max(1, int(round(duration_s / interval_s)))
    return [(duration_s * i / steps,
             x1 + (x2 - x1) * i / steps,
             y1 + (y2 - y1) * i / steps) for i in range(1, steps + 1)]


class ScrcpyTouch:
    """One control-only scrcpy server session for one device."""

    def __init__(self, adb_prefix=None, local_port=27183, width=720, height=1600):
        self._adb = list(adb_prefix) if adb_prefix else ["adb"]
        self._port = int(local_port)
        self.width, self.height = width, height
        seq = next(_INSTANCE_SEQ)
        self._scid = "%08x" % (((os.getpid() & 0xFFFF) << 15) | (seq & 0x7FFF))
        self._proc = None
        self._sock = None
        self._stderr_tail = collections.deque(maxlen=32)
        self._stderr_thread = None
        self._lock = threading.Lock()

    def _run(self, args):
        return subprocess.run(self._adb + args, capture_output=True)

    def _drain_stderr(self, pipe):
        try:
            for line in iter(pipe.readline, b""):
                text = line.decode(errors="replace").strip()
                if text:
                    self._stderr_tail.append(text)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def start(self, timeout=10.0):
        if not os.path.exists(_JAR):
            raise ScrcpyTouchError(f"scrcpy server not found at {_JAR}")
        pushed = self._run(["push", _JAR, _REMOTE_JAR])
        if pushed.returncode != 0:
            raise ScrcpyTouchError("adb push failed: "
                                   + pushed.stderr.decode(errors="replace").strip())
        socket_name = f"scrcpy_{self._scid}"
        fwd = self._run(["forward", f"tcp:{self._port}", f"localabstract:{socket_name}"])
        if fwd.returncode != 0:
            raise ScrcpyTouchError("adb forward failed: "
                                   + fwd.stderr.decode(errors="replace").strip())
        self._stderr_tail.clear()
        self._proc = subprocess.Popen(
            self._adb + ["shell", f"CLASSPATH={_REMOTE_JAR}", "app_process", "/",
                         "com.genymobile.scrcpy.Server", VERSION,
                         f"scid={self._scid}", "log_level=warn",
                         "tunnel_forward=true", "video=false", "audio=false",
                         "control=true", "send_device_meta=false",
                         "send_dummy_byte=true", "clipboard_autosync=false",
                         "power_on=false", "cleanup=true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        # Drain stderr continuously so a long-lived server can never block on a full pipe.
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,),
            name="scrcpy-stderr", daemon=True,
        )
        self._stderr_thread.start()
        # adb forward accepts a TCP connection before the server listens and
        # then drops it, so retry until the server's dummy byte arrives.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self._stderr_thread.join(timeout=0.5)
                err = "; ".join(self._stderr_tail)
                self.stop()
                raise ScrcpyTouchError(f"scrcpy server exited: {err}")
            try:
                sock = socket.create_connection(("127.0.0.1", self._port), timeout=1.0)
                sock.settimeout(1.0)
                if sock.recv(1) == b"\x00":
                    sock.settimeout(5.0)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._sock = sock
                    return self
                sock.close()
            except OSError:
                pass
            time.sleep(0.1)
        self.stop()
        raise ScrcpyTouchError("could not connect to the scrcpy control socket")

    def _send(self, action, x, y, pressure=1.0):
        if self._sock is None:
            raise ScrcpyTouchError("scrcpy touch is not connected")
        try:
            self._sock.sendall(touch_message(action, x, y, self.width, self.height, pressure))
        except OSError as exc:
            raise ScrcpyTouchError(f"scrcpy control socket failed: {exc}") from exc

    def tap(self, x, y, hold_ms=50):
        with self._lock:
            self._send(ACTION_DOWN, x, y)
            time.sleep(hold_ms / 1000.0)
            self._send(ACTION_UP, x, y, pressure=0.0)

    def swipe(self, x1, y1, x2, y2, duration_ms):
        duration_s = max(0.0, duration_ms / 1000.0)
        with self._lock:
            down_at = time.monotonic()
            self._send(ACTION_DOWN, x1, y1)
            for delay, x, y in swipe_points(x1, y1, x2, y2, duration_s):
                remaining = down_at + delay - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                self._send(ACTION_MOVE, x, y)
            if END_HOLD_S > 0:
                time.sleep(END_HOLD_S)
            self._send(ACTION_UP, x2, y2, pressure=0.0)

    def is_alive(self):
        return (self._sock is not None and self._proc is not None
                and self._proc.poll() is None)

    def stop(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._run(["forward", "--remove", f"tcp:{self._port}"])
