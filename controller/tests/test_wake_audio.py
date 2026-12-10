"""HA verification negotiation, request compatibility and byte integrity."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import _oww_stub
_oww_stub.install()
try:
    import em_device
    import em_esphome as esphome
    import em_control_handlers as handlers
    import em_listen
    import em_ns
    import em_speechgate
    import em_state
    import em_turn_record
    import em_turnclock
finally:
    _oww_stub.uninstall()
from esphome.vendor import api_pb2 as pb
from esphome.feature_flags import VoiceAssistantFeature


def satellite():
    return esphome.EchoMuseSatellite(
        device_id="test", label="Test", mac_address="02:EC:00:00:00:01",
        oww_model_id="hey_jarvis", oww_model_info=None,
        on_disconnected_cb=lambda *_: None)


def test_subscription_ack_unsubscribe_disconnect_and_old_firmware(monkeypatch):
    async def run():
        dev = em_device.Device("test", "127.0.0.1", ["wake_audio"], Mock())
        dev.control_ws.send = AsyncMock()
        monkeypatch.setitem(em_state.devices, "test", dev)
        sat = satellite()
        server = SimpleNamespace(get_satellite=lambda: sat)
        monkeypatch.setattr(esphome, "get_server", lambda _: server)
        for flags, subscribe in [(8, True), (0, True), (8, True), (8, False)]:
            list(sat.handle_message(pb.SubscribeVoiceAssistantRequest(
                flags=flags, subscribe=subscribe)))
            await asyncio.sleep(0)
        list(sat.handle_message(pb.SubscribeVoiceAssistantRequest(flags=8, subscribe=True)))
        await asyncio.sleep(0)
        await dev.send_control({"type": "ack"})
        esphome.DeviceESPhomeServer._on_satellite_disconnected(
            SimpleNamespace(_active_satellite=sat, device_id="test"), sat)
        await asyncio.sleep(0)
        messages = [json.loads(c.args[0]) for c in dev.control_ws.send.call_args_list]
        assert [m["ms"] for m in messages if m["type"] == "listen_preroll"] == [
            1500, 0, 1500, 0, 1500, 1500, 0]
        dev.capabilities = []
        dev.control_ws.send.reset_mock()
        await dev.send_listen_preroll(True)
        dev.control_ws.send.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize("missing", [None, "barge", "wanted", "preroll", "leadMs", "old", "button", "continuation", "announcement", "session"])
def test_request_fields_only_for_verifiable_session_wakes(missing):
    sat = satellite()
    sat.wake_word_audio_wanted = missing != "wanted"
    wake = dict(preroll=True, leadMs=1520, score=.91, threshold=.5)
    if missing == "preroll": wake["preroll"] = False
    if missing == "leadMs": wake["leadMs"] = 0
    if missing == "old": wake = dict(score=.91, threshold=.5)
    trigger = {"button": "button", "continuation": "continuation",
               "announcement": "start_conversation", "barge": "barge-in"}.get(missing, "wakeword-dev(.91)")
    trace = em_turn_record.TurnTrace(trigger=trigger, wake_info=wake)
    fields = sat._wake_audio_request_fields(
        SimpleNamespace(listen_session=None if missing == "session" else 7), trace, "" if missing == "barge" else "Hey Jarvis")
    request = pb.VoiceAssistantRequest(start=True, **fields)
    if missing not in (None, "barge"):
        assert request.SerializeToString() == pb.VoiceAssistantRequest(start=True).SerializeToString()
    else:
        assert fields == dict(wake_word_id="hey_jarvis", wake_word_audio_bytes=48640,
                              wake_word_probability=.91, wake_word_probability_cutoff=.5)


def test_verification_stream_preserves_all_held_frames_without_gate_or_ns(monkeypatch):
    async def run():
        sat = satellite()
        sat._wake_audio_turn = True
        sat._transport = SimpleNamespace(is_closing=lambda: False)
        sent = []
        sat._send_one = sent.append
        dev = SimpleNamespace(voice_queue=asyncio.Queue(maxsize=256),
                              cancel_event=asyncio.Event(), ns_asr=True,
                              noise_floor=.003, beam_lock=AsyncMock())
        router = em_listen.SessionRouter()
        frames = [bytes([i, 0]) * 1280 for i in range(38)]
        for i, frame in enumerate(frames):
            router.frame(7, frame, 1.0)
        for frame in router.open(7, 1.1): dev.voice_queue.put_nowait(frame)
        dev.voice_queue.put_nowait(esphome.VAD_SENTINEL_END)
        monkeypatch.setattr(em_speechgate, "new_turn", Mock(side_effect=AssertionError("gate")))
        monkeypatch.setattr(em_ns, "StreamingDenoiser", Mock(side_effect=AssertionError("ns")))
        await sat._stream_mic_audio(dev, preroll_discard=0)
        audio = b"".join(m.data for m in sent if isinstance(m, pb.VoiceAssistantAudio))
        assert audio == b"".join(frames)
    asyncio.run(run())


def test_wake_metadata_survives_control_handler(monkeypatch):
    async def run():
        dev = em_device.Device("test", "127.0.0.1", [], None)
        monkeypatch.setattr(handlers, "_consider_on_device_wake_sample", lambda *a: None)
        await handlers.on_oww_wake(dev, dict(session=7, score=.9, threshold=.5,
                                           leadMs=1520, preroll=True))
        wake = dev.listen_wakes.get_nowait()
        assert (wake["leadMs"], wake["preroll"]) == (1520, True)
    asyncio.run(run())


def test_verified_boundary_is_recorded_and_missing_boundary_stays_unknown():
    sat = satellite()
    sat._trace = em_turn_record.TurnTrace()
    event = pb.VoiceAssistantEventResponse(event_type=10)
    sat._handle_voice_event(event)
    assert sat._trace.wake_word_audio_ms is None
    event.data.add(name="wake_word_audio_ms", value="1470")
    sat._handle_voice_event(event)
    assert sat._trace.wake_word_audio_ms == 1470


def test_verdict_window_fits_both_controller_timeouts():
    for now in (0, 1, 2):
        assert not em_turnclock.no_speech_verdict(now, 0, 0, False)[0]
        assert not em_turnclock.ha_vad_stalled_verdict(now, True, False, 0, 0)[0]
