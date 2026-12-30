"""MiniCPM-o's picture form: what its template's marker becomes, and that the same text typed by a user stays text."""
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


def test_every_pad_is_a_picture_and_there_is_no_video():
    d = dialect_for("qwen35moe", SOURCE)
    assert d.image_start == "" and d.video_pad == "" and d.image_ids(None, 7, 3) == [7, 7, 7]


def test_a_request_that_does_not_say_so_thinks():
    d = dialect_for("qwen35moe", SOURCE)
    assert d.template_kwargs({})["enable_thinking"] is True
    assert d.template_kwargs({"reasoning_effort": "low"})["enable_thinking"] is True
    assert d.template_kwargs({"enable_thinking": False})["enable_thinking"] is False
