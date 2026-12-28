# 004: Padding slowed down CPU scoring

**Impact.** The 6-layer student missed the 50 ms target by a wide margin: 116 ms
at p99 with INT8 weights, for 40 products per request.

## Investigation

A model call needs rectangular input, so every product in a batch is padded to
the length of the longest one. Product titles vary a lot in length. With all 40
in one batch, **47% of the tokens were padding**, and one long title slowed down
the whole request.

Sorting the 40 pairs by length and running them in smaller batches, on 150
requests from the dev set (a one-off script, not in this repository):

| Pairs per batch | Padding | p50 | p99 |
|---|---|---|---|
| 40 | 47% | 64 ms | 97 ms |
| 20 | 29% | 51 ms | 71 ms |
| 10 | 16% | 47 ms | 62 ms |
| 5 | 8% | 50 ms | 63 ms |

Below 10 the overhead of extra model calls cancels the gain.

## Fix

The benchmark sorts by length and runs batches of 10. It times one batch of 40 as
well, so the effect stays visible. In the full benchmark with 1,000 requests, the
6-layer student went from 66 to 48 ms at p50 and from 116 to 64 ms at p99. The
2-layer one went from 26 to 19 ms and from 47 to 28 ms.

The time falls less than the token count suggests, because smaller batches add
model calls.

INT8 scores depend slightly on which pairs share a batch, so nDCG is measured
again for each batch size.

## Later

In v0.5 each thread takes batches of its own, so extra model calls cost less and
batches of 4 became the best choice. See "Faster without a smaller model" in the README.

## Not done

Cutting titles at 64 tokens lowered p99 a little further in the same test. That
changes what the model reads and would need its own quality check.
