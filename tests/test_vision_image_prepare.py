from __future__ import annotations

import base64
import io
import os
from types import SimpleNamespace

import pytest
from PIL import Image

from bot.context_compaction import count_messages_tokens
from bot.openai_helper import OpenAIHelper
from bot.utils import (
    VISION_IMAGE_MAX_BYTES,
    VISION_IMAGE_MAX_SIDE,
    decode_image,
    encode_image,
    prepare_vision_image_bytes,
)


def _make_image_bytes(
    size: tuple[int, int],
    *,
    mode: str = "RGB",
    color=(40, 120, 200),
    fmt: str = "PNG",
    **save_kwargs,
) -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_small_image_untouched_prepare_and_encode():
    raw_png = _make_image_bytes((640, 480), fmt="PNG")
    out_bytes, out_mime = prepare_vision_image_bytes(raw_png, mime_type="image/png")
    assert out_bytes == raw_png
    assert out_mime == "image/png"

    raw_jpeg = _make_image_bytes((800, 600), fmt="JPEG", quality=85)
    encoded = encode_image(io.BytesIO(raw_jpeg))
    assert encoded.startswith("data:image/jpeg;base64,")
    assert decode_image(encoded) == raw_jpeg


def test_oversized_dimensions_resized_preserving_aspect_and_converted_to_jpeg():
    raw_png = _make_image_bytes((3000, 2000), fmt="PNG")
    out_bytes, out_mime = prepare_vision_image_bytes(raw_png, mime_type="image/png")

    assert out_mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        assert out_img.format == "JPEG"
        assert max(out_img.size) == VISION_IMAGE_MAX_SIDE
        # 3000x2000 -> 2048x1365
        assert out_img.size == (2048, 1365)


def test_oversized_bytes_within_max_side_compressed_without_changing_dimensions():
    # Generate high-entropy RGB noise so PNG exceeds 1.5 MiB while staying <= 2048px
    width, height = 1000, 800
    noise = os.urandom(width * height * 3)
    img = Image.frombytes("RGB", (width, height), noise)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()
    assert len(raw_png) > VISION_IMAGE_MAX_BYTES

    out_bytes, out_mime = prepare_vision_image_bytes(raw_png, mime_type="image/png")

    assert out_mime == "image/jpeg"
    assert len(out_bytes) < len(raw_png)
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.size == (width, height)


def test_no_inflation_when_not_resized_and_reencoded_jpeg_is_larger():
    # Tightly compressed noisy JPEG that would inflate if re-encoded at higher quality
    width, height = 256, 256
    img = Image.frombytes("RGB", (width, height), os.urandom(width * height * 3))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=20, optimize=True)
    raw_jpeg = buf.getvalue()

    out_bytes, out_mime = prepare_vision_image_bytes(
        raw_jpeg,
        mime_type="image/jpeg",
        max_bytes=10,  # force past fast-path without resizing
        jpeg_quality=95,
    )
    assert out_bytes == raw_jpeg
    assert out_mime == "image/jpeg"


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_transparency_modes_flattened_onto_white_rgb_background(mode: str):
    size = (2400, 100)  # oversized width forces conversion
    if mode == "RGBA":
        img = Image.new("RGBA", size, (0, 0, 0, 0))
    elif mode == "LA":
        img = Image.new("LA", size, (0, 0))
    else:
        # Palette image with index 0 marked transparent
        img = Image.new("P", size, 0)
        palette = [0, 0, 0] + [200, 50, 50] + [0, 0, 0] * 254
        img.putpalette(palette)
        img.info["transparency"] = 0

    buf = io.BytesIO()
    save_kwargs = {"transparency": 0} if mode == "P" else {}
    img.save(buf, format="PNG", **save_kwargs)

    out_bytes, out_mime = prepare_vision_image_bytes(buf.getvalue(), mime_type="image/png")

    assert out_mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        assert out_img.mode == "RGB"
        r, g, b = out_img.getpixel((10, 10))
        assert r >= 250 and g >= 250 and b >= 250


def test_16bit_grayscale_oversized_png_resized_and_preserves_mid_gray():
    img = Image.new("I;16", (2400, 1200), 32768)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    out_bytes, out_mime = prepare_vision_image_bytes(buf.getvalue(), mime_type="image/png")

    assert out_mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
        assert max(out_img.size) <= VISION_IMAGE_MAX_SIDE
        assert out_img.size == (2048, 1024)
        r, g, b = out_img.getpixel((100, 100))
        assert 120 <= r <= 136
        assert 120 <= g <= 136
        assert 120 <= b <= 136


@pytest.mark.parametrize(
    ("mode", "fill_color", "transparency"),
    [
        ("RGB", (10, 20, 30), (10, 20, 30)),
        ("L", 42, 42),
    ],
)
def test_trns_transparency_in_rgb_and_l_png_flattened_onto_white_rgb(
    mode: str, fill_color, transparency
):
    img = Image.new(mode, (2400, 100), fill_color)
    buf = io.BytesIO()
    img.save(buf, format="PNG", transparency=transparency)

    with Image.open(io.BytesIO(buf.getvalue())) as check_img:
        assert check_img.mode == mode
        assert "transparency" in check_img.info

    out_bytes, out_mime = prepare_vision_image_bytes(buf.getvalue(), mime_type="image/png")

    assert out_mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
        assert max(out_img.size) <= VISION_IMAGE_MAX_SIDE
        r, g, b = out_img.getpixel((10, 10))
        assert r >= 250 and g >= 250 and b >= 250


def test_exif_orientation_6_preserved_when_resized():
    # Raw 3000x1500 image with top half red, bottom half blue, rotated 90 CW via EXIF=6
    # After exif_transpose, dimensions become 1500x3000 (portrait), then thumbnail -> 1024x2048
    img = Image.new("RGB", (3000, 1500), (255, 0, 0))
    for x in range(1500, 3000):
        img.putpixel((x, 0), (0, 0, 255))
    exif = Image.Exif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=90)

    out_bytes, out_mime = prepare_vision_image_bytes(buf.getvalue(), mime_type="image/jpeg")

    assert out_mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as out_img:
        assert out_img.size == (1024, 2048)
        assert out_img.getexif().get(274) is None


@pytest.mark.parametrize("payload", [b"", b"not-an-image", b"\x89PNG\r\n\x1a\ncorrupt"])
def test_empty_or_corrupt_bytes_fallback_without_raising(payload: bytes):
    out_bytes, out_mime = prepare_vision_image_bytes(payload, mime_type="image/png")
    assert out_bytes == payload
    assert out_mime == "image/png"


@pytest.mark.parametrize(
    ("mime", "fmt"),
    [
        ("image/jpeg", "JPEG"),
        ("image/png", "PNG"),
        ("image/webp", "WEBP"),
    ],
)
def test_decode_image_mime_resilience_and_count_messages_tokens_compat(mime: str, fmt: str):
    raw = _make_image_bytes((128, 128), fmt=fmt)
    data_url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    assert decode_image(data_url) == raw

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    tokens = count_messages_tokens(messages, model="gpt-4o", vision_detail="low")
    assert tokens > 85  # 85 base vision tokens + text/message overhead


@pytest.mark.asyncio
async def test_inspect_image_bytes_oversized_and_small_png():
    helper = object.__new__(OpenAIHelper)
    helper.config = {
        "vision_model": "llmgateway/vision-test",
        "vision_detail": "auto",
        "vision_max_tokens": 512,
    }
    captured_urls: list[str] = []

    async def fake_chat_completion(**kwargs):
        url = kwargs["messages"][0]["content"][1]["image_url"]["url"]
        captured_urls.append(url)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))]
        )

    helper.chat_completion = fake_chat_completion

    # 1. Small PNG stays image/png with exact bytes
    small_png = _make_image_bytes((400, 300), fmt="PNG")
    res_small = await helper.inspect_image_bytes(small_png, "Describe", mime_type="image/png")
    assert res_small == "OK"
    assert captured_urls[0].startswith("data:image/png;base64,")
    assert decode_image(captured_urls[0]) == small_png

    # 2. Oversized PNG is resized & sent as image/jpeg
    big_png = _make_image_bytes((3000, 2000), fmt="PNG")
    res_big = await helper.inspect_image_bytes(big_png, "Describe", mime_type="image/png")
    assert res_big == "OK"
    assert captured_urls[1].startswith("data:image/jpeg;base64,")
    decoded_big = decode_image(captured_urls[1])
    with Image.open(io.BytesIO(decoded_big)) as img:
        assert img.format == "JPEG"
        assert img.size == (2048, 1365)
