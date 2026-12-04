#!/usr/bin/env python3
import argparse
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


PROSE = (
    "The station crew reviewed the river gauge after the morning rain. "
    "They recorded the reading in the ledger and walked downstream to inspect the old bridge. "
    "The shallow channel near the eastern bank held branches from the night before. "
    "The crew left the branches in place until the water level fell enough to work safely."
)
CODE = """def read_station_{index}(samples, minimum):
    valid = [value for value in samples if value >= minimum]
    if not valid:
        return None
    return sum(valid) / len(valid)
"""


def post(url, data):
    request = urllib.request.Request(
        url, json.dumps(data).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=1800)


def prompt_ids(base_url, workload, count):
    blocks = max(16, count // 32)
    while True:
        if workload == "prose":
            content = "\n\n".join(f"Field note {i}. {PROSE}" for i in range(blocks))
        else:
            content = "\n\n".join(CODE.format(index=i) for i in range(blocks))
        with post(f"{base_url}/tokenize", {"content": content}) as response:
            tokens = json.load(response)["tokens"]
        if len(tokens) >= count:
            return tokens[:count]
        blocks *= 2


def progress_interval(progress, prompt_count, min_tokens):
    if not progress or progress[-1]["processed"] != prompt_count:
        return None
    last = progress[-1]
    for earlier in reversed(progress[:-1]):
        chunk_tokens = last["processed"] - earlier["processed"]
        elapsed_ms = last["time_ms"] - earlier["time_ms"]
        if chunk_tokens >= min_tokens and elapsed_ms > 0:
            return {
                "tokens": chunk_tokens,
                "seconds": elapsed_ms / 1000,
                "tokens_per_second": 1000 * chunk_tokens / elapsed_ms,
            }
    return None


def run(base_url, tokens, output_count, events, batch):
    request = {
        "prompt": tokens,
        "n_predict": output_count,
        "ignore_eos": True,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        "return_progress": True,
        "stream": True,
        "sse_ping_interval": 15,
    }
    started = time.monotonic()
    first_token = last_token = final = None
    progress = []
    with post(f"{base_url}/completion", request) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            received = time.monotonic()
            event = json.loads(payload)
            events.write(json.dumps({
                "received_utc": datetime.now(timezone.utc).isoformat(), "event": event,
            }) + "\n")
            events.flush()
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("stop"):
                final = event
                break
            if "prompt_progress" in event:
                progress.append(event["prompt_progress"])
            elif event.get("tokens"):
                if first_token is None:
                    first_token = received
                last_token = received

    if final is None or first_token is None or last_token is None:
        raise RuntimeError("Completion stream ended without a result")
    timing = final["timings"]
    if (final["truncated"] or final["tokens_evaluated"] != len(tokens)
            or timing["prompt_n"] != len(tokens) or final["tokens_predicted"] != output_count):
        raise RuntimeError(f"Unexpected completion counts or truncation: {timing}")

    return {
        "prompt_tokens": len(tokens),
        "output_tokens": output_count,
        "cache_prompt": request["cache_prompt"],
        "server_timings": timing,
        "prefill_final_progress_interval": progress_interval(progress, len(tokens), 1),
        "prefill_final_batch_window": progress_interval(progress, len(tokens), min(batch, len(tokens))),
        "client_time_to_first_token_s": first_token - started,
        "client_decode_tokens_per_second": (
            (output_count - 1) / (last_token - first_token)
            if output_count > 1 and last_token > first_token else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18086")
    parser.add_argument("--workload", choices=("prose", "code"), default="prose")
    parser.add_argument("--prompt-tokens", type=int, default=200_000)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.prompt_tokens, args.output_tokens, args.batch) < 1:
        parser.error("token counts and batch size must be positive")
    tokens = prompt_ids(args.url, args.workload, args.prompt_tokens)
    fixture = json.dumps(tokens, separators=(",", ":")).encode()
    args.output.with_suffix(".tokens.json").write_bytes(fixture)
    with args.output.with_suffix(".events.jsonl").open("w") as events:
        result = run(args.url, tokens, args.output_tokens, events, args.batch)
    result["fixture_sha256"] = hashlib.sha256(fixture).hexdigest()
    result["workload"] = args.workload
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
