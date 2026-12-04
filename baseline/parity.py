#!/usr/bin/env python3
import argparse
import base64
import hashlib
import json
import math
import re
from pathlib import Path

from completion import post
from vision import solid_png


VOCAB_SIZE = 248_320
ZERO_PROB_LOG_SENTINEL = -1e30
IMAGE_PROMPT = (
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    "<|im_start|>user\n<__media__>What color is this image? Answer with one word.<|im_end|>\n"
    "<|im_start|>assistant\n<think></think>"
)


def request_json(url, request):
    with post(url, request) as response:
        return json.load(response)


def ordered_logprobs(entries):
    logprobs = {entry["id"]: entry["logprob"] for entry in entries}
    if len(logprobs) != VOCAB_SIZE or min(logprobs) != 0 or max(logprobs) != VOCAB_SIZE - 1:
        raise RuntimeError(f"Expected the full vocabulary, received {len(logprobs)} scores")
    return [logprobs[i] for i in range(VOCAB_SIZE)]


def capture_row(url, prompt, cache_prompt=False, vocabulary=True):
    result = request_json(f"{url}/completion", {
        "prompt": prompt,
        "n_predict": 1,
        "temperature": 0,
        "n_probs": VOCAB_SIZE if vocabulary else 0,
        "post_sampling_probs": False,
        "cache_prompt": cache_prompt,
    })
    row = {"timings": result["timings"], "input_tokens": result["tokens_evaluated"]}
    if vocabulary:
        entries = result["completion_probabilities"][0]["top_logprobs"]
        row["logprobs"] = ordered_logprobs(entries)
    return row


def capture(args):
    fixture = args.fixture.read_bytes()
    ids = json.loads(fixture)
    positions = sorted(set(args.positions))
    if positions[0] < 1 or positions[-1] > len(ids):
        raise ValueError("Positions are one-based prefix lengths and must be within the fixture")
    checkpoint_prefix = positions[-1] - 512 if args.checkpoint else None
    if checkpoint_prefix is not None and checkpoint_prefix <= 0:
        raise ValueError("Checkpoint probe needs more than 512 prompt tokens")
    rows = {}
    if args.image:
        image = solid_png((255, 0, 0))
        rows["red-image"] = capture_row(args.url, {
            "prompt_string": IMAGE_PROMPT,
            "multimodal_data": [base64.b64encode(image).decode()],
        })
    prior_position = None
    for position in positions:
        if args.checkpoint and position == positions[-1]:
            if prior_position != checkpoint_prefix:
                capture_row(args.url, ids[:checkpoint_prefix], vocabulary=False)
            slot = f"{args.url}/slots/0?action="
            filename = "parity-prefix.bin"
            request_json(slot + "save", {"filename": filename})
            request_json(slot + "erase", {})
            request_json(slot + "restore", {"filename": filename})
            resumed = capture_row(args.url, ids[:position], cache_prompt=True)
            timings = resumed["timings"]
            if (resumed["input_tokens"] != position or not timings["cache_n"]
                    or sum(timings[k] for k in ("cache_n", "prompt_n")) != position):
                raise RuntimeError(f"Restored slot did not evaluate the expected prompt: {timings}")
            rows[f"{position}-resumed"] = resumed
        row = capture_row(args.url, ids[:position])
        if row["input_tokens"] != position or row["timings"]["prompt_n"] != position:
            raise RuntimeError(f"Fresh parity capture did not evaluate {position} tokens")
        rows[str(position)] = row
        prior_position = position
    result = {"fixture_sha256": hashlib.sha256(fixture).hexdigest(), "rows": rows}
    args.output.write_text(json.dumps(result) + "\n")


def capture_decode(args):
    fixture = args.fixture.read_bytes()
    ids = json.loads(fixture)
    request = {
        "prompt": ids,
        "n_predict": args.tokens,
        "temperature": 0,
        "seed": 42,
        "ignore_eos": True,
        "n_probs": VOCAB_SIZE,
        "post_sampling_probs": False,
        "cache_prompt": False,
        "stream": True,
    }
    rows = []
    final = None
    with post(f"{args.url}/completion", request) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("stop"):
                final = event
                break
            for prob in event.get("completion_probabilities", []):
                rows.append({"token": prob["id"], "logprobs": ordered_logprobs(prob["top_logprobs"])})
    if final is None or final["timings"]["prompt_n"] != len(ids) or final["truncated"]:
        raise RuntimeError("Decode probe did not finish evaluating the full fixture")
    if len(rows) != args.tokens:
        raise RuntimeError(f"Expected {args.tokens} decode distributions, received {len(rows)}")
    result = {"fixture_sha256": hashlib.sha256(fixture).hexdigest(), "prompt_tokens": len(ids), "rows": rows}
    with args.output.open("w") as output:
        json.dump(result, output)
        output.write("\n")


def score(reference, candidate):
    if len(reference) != VOCAB_SIZE or len(candidate) != VOCAB_SIZE:
        raise ValueError("Both distributions must cover the full vocabulary")
    ref_top = max(range(VOCAB_SIZE), key=reference.__getitem__)
    cand_top = max(range(VOCAB_SIZE), key=candidate.__getitem__)
    ref_normalization = math.log(math.fsum(map(math.exp, reference)))
    cand_normalization = math.log(math.fsum(map(math.exp, candidate)))
    terms = []
    missing_support = 0
    for log_p, log_q in zip(reference, candidate):
        if log_p <= ZERO_PROB_LOG_SENTINEL:
            continue
        if log_q <= ZERO_PROB_LOG_SENTINEL:
            missing_support += 1
        else:
            log_p -= ref_normalization
            log_q -= cand_normalization
            terms.append(math.exp(log_p) * (log_p - log_q))
    return {
        "kl_reference_candidate": None if missing_support else max(0.0, math.fsum(terms)),
        "candidate_zero_probability_on_reference_support": missing_support,
        "reference_top1": ref_top,
        "candidate_top1": cand_top,
        "reference_margin_at_disagreement": (
            None if ref_top == cand_top else reference[ref_top] - reference[cand_top]
        ),
    }


def compare(args):
    reference = json.loads(args.reference.read_text())
    candidate = json.loads(args.candidate.read_text())
    if reference["fixture_sha256"] != candidate["fixture_sha256"]:
        raise ValueError("The capture files have different input fixtures")
    scores = {}
    for label, row in candidate["rows"].items():
        ref = reference["rows"][label.removesuffix("-resumed")]
        if row["input_tokens"] != ref["input_tokens"]:
            raise ValueError(f"Input token count differs for {label}")
        scores[label] = score(ref["logprobs"], row["logprobs"])
    if scores:
        print(json.dumps({
            "top1_agreement": sum(r["reference_top1"] == r["candidate_top1"] for r in scores.values()) / len(scores),
            "positions": scores,
        }, indent=2))


def compare_decode(args):
    reference = json.loads(args.reference.read_text())
    candidate = json.loads(args.candidate.read_text())
    if reference["fixture_sha256"] != candidate["fixture_sha256"]:
        raise ValueError("The capture files have different input fixtures")
    ref_rows = reference["rows"]
    cand_rows = candidate["rows"]
    positions = list(range(min(len(ref_rows), len(cand_rows))))
    if args.mtp_log:
        prompt_tokens = candidate["prompt_tokens"]
        checks = []
        with args.mtp_log.open(errors="replace") as log:
            for line in log:
                match = re.search(r"task\s+(\d+)\s+\| accepted (\d+)/(\d+) draft tokens, new n_tokens = (\d+)", line)
                if match:
                    task, accepted, drafted, length = map(int, match.groups())
                    if length >= prompt_tokens:
                        checks.append((task, accepted, drafted, length))
        if not checks:
            raise RuntimeError("No speculative verification steps at the probe depth")
        last_task = checks[-1][0]
        # The slot holds all emitted tokens except the replacement sampled on rejection.
        positions = sorted({length - prompt_tokens + 1 for task, accepted, drafted, length in checks
                            if task == last_task and accepted < drafted and length - prompt_tokens + 1 in positions})
        if not positions:
            raise RuntimeError("No rejection with a subsequent captured distribution")
    results = {}
    for i in positions:
        prefix_matches = all(ref["token"] == cand["token"] for ref, cand in zip(ref_rows[:i], cand_rows[:i]))
        result = {"prefix_matches": prefix_matches}
        if prefix_matches:
            result.update(score(ref_rows[i]["logprobs"], cand_rows[i]["logprobs"]))
        results[i + 1] = result
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("--url", required=True)
    collect.add_argument("--fixture", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--positions", nargs="+", type=int, required=True)
    collect.add_argument("--checkpoint", action="store_true")
    collect.add_argument("--image", action="store_true")
    collect.set_defaults(action=capture)
    compare_files = commands.add_parser("compare")
    compare_files.add_argument("reference", type=Path)
    compare_files.add_argument("candidate", type=Path)
    compare_files.set_defaults(action=compare)
    decode = commands.add_parser("capture-decode")
    decode.add_argument("--url", required=True)
    decode.add_argument("--fixture", type=Path, required=True)
    decode.add_argument("--output", type=Path, required=True)
    decode.add_argument("--tokens", type=int, default=12)
    decode.set_defaults(action=capture_decode)
    decode_compare = commands.add_parser("compare-decode")
    decode_compare.add_argument("reference", type=Path)
    decode_compare.add_argument("candidate", type=Path)
    decode_compare.add_argument("--mtp-log", type=Path)
    decode_compare.set_defaults(action=compare_decode)
    args = parser.parse_args()
    if args.action is capture_decode and args.tokens < 1:
        parser.error("decode token count must be positive")
    args.action(args)


if __name__ == "__main__":
    main()
