from app.config import Settings
from app.services import FunAsrService, _pcm_to_float32


class StubVadModel:
    def generate(self, **_: object) -> list[dict[str, object]]:
        return [{"value": [[120, -1], [-1, 840], [1000, 1400]]}]


def test_pcm_conversion_is_normalized() -> None:
    result = _pcm_to_float32(b"\x00\x80\x00\x00\xff\x7f")

    assert result.shape == (3,)
    assert result[0] == -1.0
    assert result[1] == 0.0
    assert 0.99 < result[2] <= 1.0


def test_streaming_vad_result_is_mapped_to_events() -> None:
    service = FunAsrService(Settings(_env_file=None))
    service._vad_model = StubVadModel()

    events = service._process_vad_sync(b"\x00\x00" * 3200, {}, False)

    assert events[0].speech_started and not events[0].speech_ended
    assert events[1].speech_ended and not events[1].speech_started
    assert events[2].speech_started and events[2].speech_ended
