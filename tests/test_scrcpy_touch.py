"""Wire format and gesture shape for the scrcpy fast-touch path."""
import struct

import scrcpy_touch as st


def test_touch_message_matches_scrcpy_v5_layout():
    msg = st.touch_message(st.ACTION_DOWN, 559, 702, 720, 1600)
    assert len(msg) == 32
    fields = struct.unpack(">BBqiiHHHii", msg)
    assert fields == (2, 0, -2, 559, 702, 720, 1600, 0xFFFF, 0, 0)
    up = struct.unpack(">BBqiiHHHii", st.touch_message(st.ACTION_UP, 1, 2, 720, 1600, 0.0))
    assert up[1] == 1 and up[7] == 0


def test_swipe_points_are_evenly_timed_and_end_on_target():
    pts = st.swipe_points(100, 200, 300, 600, 0.2)
    assert len(pts) == 20
    assert pts[-1] == (0.2, 300, 600)
    delays = [d for d, _, _ in pts]
    assert delays == sorted(delays) and abs(delays[0] - 0.01) < 1e-9


class _FakeTouch:
    def __init__(self):
        self.calls = []

    def tap(self, *a):
        self.calls.append(("tap",) + a)

    def is_alive(self):
        return True


class _BrokenTouch(_FakeTouch):
    def tap(self, *a):
        raise st.ScrcpyTouchError("socket closed")

    def stop(self):
        pass


def test_bridge_uses_fast_touch_and_falls_back_on_failure(monkeypatch):
    import bridge
    shell = []
    monkeypatch.setattr(bridge, "run_shell_input", lambda cmd: shell.append(cmd))
    monkeypatch.setattr(bridge, "RUN_MODE", "PC_ADB")
    monkeypatch.setattr(bridge, "POST_TAP_S", 0.0)
    monkeypatch.setattr(bridge, "_next_gesture_not_before", 0.0)

    fake = _FakeTouch()
    monkeypatch.setattr(bridge, "_fast_touch", fake)
    bridge.tap(10, 20)
    assert fake.calls == [("tap", 10, 20, 50)] and shell == []

    monkeypatch.setattr(bridge, "_fast_touch", _BrokenTouch())
    monkeypatch.setattr(bridge, "_next_gesture_not_before", 0.0)
    bridge.tap(10, 20)
    assert shell == ["input swipe 10 20 10 20 50"]
    assert bridge._fast_touch is None
