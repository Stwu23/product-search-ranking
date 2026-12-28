# 005: Idle threads of one model slowed down the other

**Impact.** The first timing of the two-step ranker was wrong. It showed the 2-layer
model at 45 ms and the 6-layer one at 85 ms per request, about twice their real
time, and every two-step setting looked slower than it is. The numbers were thrown
away before anything was decided from them.

## What looked wrong

The 2-layer model does about a third of the work of the 6-layer one, but took more
than half as long. The machine also reported a load above 6, with 4 cores and 4
threads requested.

## Investigation

Each ONNX Runtime session had its own 4 threads. After a call, these threads do not
sleep at once. They keep checking for new work for a while, which uses a full core
each. With one model that helps, because the next batch arrives soon. With two
models taking turns, the waiting threads of one compete with the working threads of
the other.

p50 and p99 for 40 products, on 90 requests from the dev set (a one-off script, not
in this repository):

| Setup | 2-layer | 6-layer |
|---|---|---|
| Only one model in use | 20 / 26 ms | 49 / 66 ms |
| Taking turns, own threads (the first timing) | 47 / 60 ms | 85 / 100 ms |
| Taking turns, waiting threads sleep at once | 26 / 33 ms | 67 / 83 ms |
| Taking turns, one shared set of threads | 20 / 26 ms | 50 / 64 ms |

## Fix

Give every session one thread and let one shared pool run several small batches at
the same time. A session with one thread has no waiting threads, so models cannot
disturb each other. It also turned out to be faster for a single model, see
"Faster without a smaller model" in the README.

The earlier latency results are not affected: `bench_latency.py` uses one model at a time.
