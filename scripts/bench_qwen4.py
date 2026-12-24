#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B on the vLLM OpenAI-compatible endpoint."""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request


def one_request(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    stream: bool = True,
):
    url = f"http://{host}:{port}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": -1 if temperature == 0 else 20,
        "top_p": 1.0 if temperature == 0 else 0.95,
        "stream": stream,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    first_t = None
    times = []
    text_parts = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        if not stream:
            body = json.loads(resp.read().decode())
            t1 = time.perf_counter()
            choice = body["choices"][0]
            ct = body.get("usage", {}).get("completion_tokens", max_tokens)
            return {
                "ttft_s": t1 - t0,
                "latency_s": t1 - t0,
                "tpot_s": float("nan"),
                "chunks": 1,
                "completion_tokens": ct,
                "text": choice["text"],
                "decode_tps": (ct / (t1 - t0)) if (t1 - t0) > 0 else 0.0,
            }
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload_s = line[5:].strip()
            if payload_s == "[DONE]":
                continue
            try:
                obj = json.loads(payload_s)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            delta = ch.get("text", "")
            now = time.perf_counter()
            if delta:
                if first_t is None:
                    first_t = now
                times.append(now)
                text_parts.append(delta)
    end_t = time.perf_counter()
    if first_t is None:
        first_t = end_t
    n_tokens = len(times)
    if usage and usage.get("completion_tokens"):
        n_tokens = usage["completion_tokens"]
    decode_elapsed = times[-1] - first_t if len(times) > 1 else 0.0
    tpot = (
        decode_elapsed / (n_tokens - 1)
        if n_tokens > 1 and decode_elapsed > 0
        else float("nan")
    )
    return {
        "ttft_s": first_t - t0,
        "latency_s": end_t - t0,
        "tpot_s": tpot,
        "chunks": len(times),
        "completion_tokens": n_tokens,
        "text": "".join(text_parts),
        "decode_tps": (n_tokens - 1) / decode_elapsed
        if n_tokens > 1 and decode_elapsed > 0
        else 0.0,
    }


def worker(out_list, idx, host, port, model, prompt, max_tokens, delay):
    if delay:
        time.sleep(delay)
    try:
        out_list[idx] = one_request(host, port, model, prompt, max_tokens)
    except Exception as exc:
        out_list[idx] = {"error": repr(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ports", default="18000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument(
        "--prompt", default="The capital of France is"
    )
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--requests", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--stream", action="store_true", default=True)
    ap.add_argument("--non-stream", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    ports = [int(p) for p in args.ports.split(",")]
    stream = not args.non_stream
    # warmup / first request
    first = one_request(
        args.host,
        ports[0],
        args.model,
        args.prompt,
        min(args.max_tokens, 4),
        args.temperature,
        stream=stream,
    )
    print("first_request:", json.dumps({k: v for k, v in first.items() if k != "text"}, ensure_ascii=False), flush=True)
    print("first_text:", repr(first.get("text", "")), flush=True)

    results = []
    for r in range(args.requests):
        outs = [None] * args.concurrency
        threads = []
        t0 = time.perf_counter()
        for c in range(args.concurrency):
            port = ports[c % len(ports)]
            t = threading.Thread(
                target=worker,
                args=(
                    outs,
                    c,
                    args.host,
                    port,
                    args.model,
                    args.prompt,
                    args.max_tokens,
                    r * 0.0,
                ),
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        ok = [o for o in outs if o and "error" not in o]
        if ok:
            tpots = [o["tpot_s"] for o in ok if o["tpot_s"] == o["tpot_s"]]
            avg_tpot = statistics.mean(tpots) if tpots else float("nan")
            avg_ttft = statistics.mean(o["ttft_s"] for o in ok)
            total_tokens = sum(o["completion_tokens"] for o in ok)
            total_chunks = sum(o["chunks"] for o in ok)
            avg_decode_tps = statistics.mean(
                o["decode_tps"] for o in ok if o.get("decode_tps")
            ) if any(o.get("decode_tps") for o in ok) else 0.0
            results.append(
                {
                    "round": r,
                    "wall_s": wall,
                    "avg_ttft_s": avg_ttft,
                    "avg_tpot_s": avg_tpot,
                    "avg_decode_tps": avg_decode_tps,
                    "total_completion_tokens": total_tokens,
                    "total_chunks": total_chunks,
                    "throughput_tps": total_tokens / wall if wall else 0,
                    "sample_text": ok[0]["text"][:120],
                }
            )
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        else:
            print("round", r, "all failed:", outs, flush=True)
    if results:
        tpots = [
            x["avg_tpot_s"]
            for x in results
            if x["avg_tpot_s"] == x["avg_tpot_s"]
        ]
        print(
            "summary:",
            json.dumps(
                {
                    "avg_tpot_s": statistics.mean(tpots) if tpots else float("nan"),
                    "avg_decode_tps": statistics.mean(
                        x["avg_decode_tps"] for x in results
                    ),
                    "avg_throughput_tps": statistics.mean(
                        x["throughput_tps"] for x in results
                    ),
                    "avg_wall_s": statistics.mean(x["wall_s"] for x in results),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
