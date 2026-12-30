"""MiniCPM-o's picture form: what its template's marker becomes, and that the same text typed by a user stays text. Its
video form: a moment's picture, the sound from it to the next one's, nothing between them."""
from serve.engine.vision import VideoRows, video_rows
from serve.models import dialect_for
from serve.models.minicpmo import PICTURE, MiniCPMO

SOURCE = """{%- for m in messages %}<|im_start|>{{ m.role }}
{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}(<image>./</image>)
{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


def test_the_template_chooses_the_dialect():
    assert isinstance(dialect_for("qwen35moe", SOURCE), MiniCPMO)
    assert dialect_for("qwen35moe", SOURCE.replace(PICTURE, "")).name == "qwen"


def test_pictures_are_numbered_over_the_conversation():
    d = dialect_for("qwen35moe", SOURCE)
    image = {"type": "image", "source": "x"}
    text = d.template(SOURCE).render([{"role": "user", "content": [image, {"type": "text", "text": "a"}]}, {"role": "assistant", "content": "b"},
                                      {"role": "user", "content": [image, image, {"type": "text", "text": "c"}]}])
    assert PICTURE not in text
    assert [f"<image_id>{i}</image_id>{d.image_pad}" in text for i in range(4)] == [True, True, True, False]
    assert text.count(d.image_pad) == 3


def test_every_pad_is_a_picture_and_a_video_is_its_pictures():
    d = dialect_for("qwen35moe", SOURCE)
    assert d.image_start == "" and d.video_pad == "<|video_pad|>" and d.image_ids(None, 7, 3) == [7, 7, 7]
    assert d.hears_video is True


def test_a_video_without_sound_is_its_pictures_a_line_each():
    d = dialect_for("qwen35moe", SOURCE)
    pad = "<|video_pad|>" * 4
    assert d.video_text([0.0, 1.0, 2.0], 4) == "\n".join([pad] * 3)


def test_a_video_with_sound_puts_each_sound_behind_its_picture_and_nothing_between():
    d = dialect_for("qwen35moe", SOURCE)
    pad = "<|video_pad|>"
    sound = lambda n: f"<|audio_start|>{pad * n}<|audio_end|>"
    assert d.video_text([0.0, 1.0, 2.0], 4, sound=[10, 12, 9]) == pad * 4 + sound(10) + pad * 4 + sound(12) + pad * 4 + sound(9)


def test_a_moment_with_no_sound_has_no_sound_marks():
    d = dialect_for("qwen35moe", SOURCE)
    pad = "<|video_pad|>"
    assert d.video_text([0.0, 1.0], 4, sound=[10, 0]) == pad * 4 + f"<|audio_start|>{pad * 10}<|audio_end|>" + pad * 4
    assert d.video_text([0.0, 1.0], 4, sound=[0, 0]) == pad * 4 + pad * 4
    assert "<|audio" not in d.video_text([0.0, 1.0], 4, sound=None)


def test_video_rows_reads_the_sound_behind_each_moment():
    assert video_rows("OK 3 12 1 80 0.0,1.0,2.0") == VideoRows(3, 12, [0.0, 1.0, 2.0])
    assert video_rows("OK 3 12 1 80 0.0,1.0,2.0 sound=10,12,0") == VideoRows(3, 12, [0.0, 1.0, 2.0], sound=[10, 12, 0])
    assert video_rows("OK 1 6 1 40 0.0 sound=6").sound == [6]


def test_the_tts_lead_comes_only_with_sound_and_thinking_off():
    d = dialect_for("qwen35moe", SOURCE)
    heard = d.video_text([0.0, 1.0], 4, sound=[10, 10])
    mute = d.video_text([0.0, 1.0], 4)
    assert d.reply_tts_lead([heard], {"enable_thinking": False}) == "<|tts_bos|>"
    assert d.reply_tts_lead([heard], {"enable_thinking": True}) == ""
    assert d.reply_tts_lead([mute], {"enable_thinking": False}) == ""
    assert d.reply_tts_lead([], {"enable_thinking": False}) == ""
    assert "<|tts_eos|>" in d.stop_texts


def test_a_sound_clip_is_its_rows_between_the_sound_marks():
    d = dialect_for("qwen35moe", SOURCE)
    assert d.audio_marker and d.audio_marker != d.video_marker and d.audio_marker not in SOURCE
    assert d.audio_text(30) == "<|audio_start|>" + d.video_pad * 30 + "<|audio_end|>"
    assert d.reply_tts_lead([d.audio_text(30)], {"enable_thinking": False}) == "<|tts_bos|>"
    assert d.reply_tts_lead([d.audio_text(30)], {"enable_thinking": True}) == ""


def test_a_plain_model_reads_no_sound_clip():
    d = dialect_for("qwen35moe", "{% for m in messages %}{{ m.content }}{% endfor %}")
    assert d.name == "qwen" and d.audio_marker == ""


def test_the_sound_marker_replaces_the_clip_and_keeps_the_text_beside_it():
    import serve.models.minicpmo as M
    d = dialect_for("qwen35moe", SOURCE)
    text = d.template(SOURCE).render([{"role": "user", "content": [{"type": "audio", "source": "x"}, {"type": "text", "text": "What is said?"}]}])
    assert M.AUDIO in text and text.index(M.AUDIO) < text.index("What is said?")
    assert "\n" not in text.split(M.AUDIO)[1].split("<|im_end|>")[0]       # omni form: nothing between the clip and what follows


def test_a_request_that_does_not_say_so_thinks():
    d = dialect_for("qwen35moe", SOURCE)
    assert d.template_kwargs({})["enable_thinking"] is True
    assert d.template_kwargs({"reasoning_effort": "low"})["enable_thinking"] is True
    assert d.template_kwargs({"enable_thinking": False})["enable_thinking"] is False


def test_audio_parts_reach_the_conversation_as_sound_items():
    from serve.frontend import _has_image, _parts_of, media_of
    wav = "data:audio/wav;base64,UklGRg=="
    openai = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    assert _has_image([openai]) and _parts_of([openai, {"type": "text", "text": "hi"}])[0] == {"type": "audio", "source": wav}
    assert _parts_of([{"type": "audio_url", "audio_url": {"url": "/x/clip.mp3"}}])[0] == {"type": "audio", "source": "/x/clip.mp3"}
    assert _parts_of([{"type": "audio", "source": {"type": "base64", "media_type": "audio/mp3", "data": "QQ=="}}])[0]["source"] == "data:audio/mp3;base64,QQ=="
    assert _parts_of([{"type": "input_audio", "input_audio": {"url": "/x/a.wav"}}])[0]["source"] == "/x/a.wav"
    msgs = [{"role": "user", "content": [{"type": "text", "text": "q"}] + _parts_of([openai])}]
    assert [m["type"] for m in media_of(msgs)] == ["audio"]
    assert media_of(msgs)[0]["role"] == "user"
