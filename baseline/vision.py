#!/usr/bin/env python3
import argparse
import base64
import json
import struct
import zlib
from pathlib import Path

from completion import post


def png_chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data)))


def solid_png(rgb):
    size = 256
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + bytes(rgb) * size) * size
    return (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
            + png_chunk(b"IDAT", zlib.compress(pixels)) + png_chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for color, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
        fixture = solid_png(rgb)
        (args.output.parent / f"vision-{color}.png").write_bytes(fixture)
        image_url = "data:image/png;base64," + base64.b64encode(fixture).decode()
        request = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "What color is this image? Answer with one word."},
            ]}],
            "max_tokens": 32,
            "temperature": 0,
            "seed": 42,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with post(f"{args.url}/v1/chat/completions", request) as response:
            result = json.load(response)
        answer = result["choices"][0]["message"]["content"] or ""
        results.append({"expected": color, "match": answer.strip().lower().rstrip(".") == color,
                        "response": result})
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    if not all(result["match"] for result in results):
        raise SystemExit("Image color probe did not match both fixtures")


if __name__ == "__main__":
    main()
