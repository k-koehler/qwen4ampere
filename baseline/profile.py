#!/usr/bin/env python3
import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path


def token_times(events):
    times = {}
    with events.open() as stream:
        for line in stream:
            row = json.loads(line)
            event = row["event"]
            if event.get("tokens") and not event.get("stop") and "prompt_progress" not in event:
                times[event["tokens_predicted"]] = int(datetime.fromisoformat(row["received_utc"]).timestamp() * 1e9)
    return times


def kernel_group(name, grid_x, grid_y):
    if "flash_attn" in name:
        return "QSA attention"
    if "lightning_indexer" in name or ("k_get_rows" in name and "dequantize_q8_0" in name):
        return "QSA key gather and scoring"
    if "top_k_" in name or "DeviceRadixSort" in name:
        return "QSA top-k and mask"
    if "topk_moe" in name or "moe_weighted_reduction" in name or ("mul_mat_vec_q" in name and grid_y == 8):
        return "Routed experts and routing"
    if "gated_delta_net" in name:
        return "Gated DeltaNet state update"
    if "mul_mat_vec_q" in name and grid_x == 248320:
        return "Output projection"
    return "Other kernels"


def busy_time(intervals, start, end):
    busy = 0
    last = start
    for begin, finish in sorted(intervals):
        busy += max(0, min(finish, end) - max(begin, last))
        last = max(last, finish)
    return busy


def summarize(db, events, first, last):
    ns_per_ms = 1_000_000
    clock = token_times(events)
    origin, = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
    start, end = clock[first] - origin, clock[last] - origin
    window = start, end
    tokens = last - first
    scale = tokens * ns_per_ms

    kernels = Counter()
    kernel_names = Counter()
    intervals = []
    for name, x, y, begin, finish in db.execute("""
        SELECT s.value, k.gridX, k.gridY, k.start, k.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id
        WHERE k.start >= ? AND k.start < ?
    """, window):
        elapsed = finish - begin
        kernels[kernel_group(name, x, y)] += elapsed
        kernel_names[name] += elapsed
        intervals.append((begin, finish))

    copies = Counter()
    for kind, size, begin, finish in db.execute("""
        SELECT e.label, m.bytes, m.start, m.end
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN ENUM_CUDA_MEMCPY_OPER e ON m.copyKind = e.id
        WHERE m.start >= ? AND m.start < ?
    """, window):
        copies[kind] += size
        intervals.append((begin, finish))

    synchronization = db.execute("""
        SELECT COALESCE(SUM(r.end-r.start), 0), COUNT(*)
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
        WHERE r.start >= ? AND r.start < ? AND s.value LIKE 'cuda%Synchronize%'
    """, window).fetchone()
    return {
        "emitted_tokens": tokens,
        "wall_ms_per_token": (end - start) / scale,
        "gpu_kernel_or_copy_busy_ms_per_token": busy_time(intervals, start, end) / scale,
        "kernel_group_ms_per_token": {n: ns / scale for n, ns in kernels.most_common()},
        "kernel_name_ms_per_token": {n: ns / scale for n, ns in kernel_names.most_common()},
        "cuda_copy_bytes_per_token": {kind: size / tokens for kind, size in copies.items()},
        "runtime_synchronize_ms_per_token": synchronization[0] / scale,
        "runtime_synchronize_calls_per_token": synchronization[1] / tokens,
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize single-stream Qwen4 decode from an Nsight SQLite export")
    parser.add_argument("trace", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("--first", type=int, default=12)
    parser.add_argument("--last", type=int, default=84)
    args = parser.parse_args()
    if args.last <= args.first:
        parser.error("the last token must follow the first token")
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(summarize(db, args.events, args.first, args.last), indent=2))


if __name__ == "__main__":
    main()
