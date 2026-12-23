# 003: A long-text run became several times slower without any error

**Impact.** Training on titles took under two minutes. The same experiment on
longer product text had not finished after more than seven minutes.

## Investigation

1. The GPU reported close to 100% use but drew only 15-30 W of about 119 W, so it
   was mostly waiting.
2. Temperature was about 60 C and no thermal or power limit was active.
3. The laptop's power mode was the first suspect. Changing it coincided with
   higher clocks, but they fell again later, so it was not the full explanation.
4. Per-process counters showed 7.6 GB of GPU memory plus **1.1 GB of shared
   memory**. Windows had moved part of the job into system memory, which the GPU
   reaches over a much slower link.

Attention memory grows with the square of the text length, so going from about 64
to 256 tokens with the same batch size used up the 8 GB card.

## Fix

- Training may use at most 75% of GPU memory and now stops with an out-of-memory
  error instead of spilling silently.
- Long text uses smaller batches with gradient accumulation, so each optimiser
  step still sees about the same number of pairs.

## It happened again, in scoring

The cap covered training only. Scoring the training set with the larger model
used batches of 256 long texts, spilled 3.3 GB and was still running after four
hours, when it was stopped. It printed no progress, so nothing looked wrong.

- Batches are now limited by total tokens instead of rows, which cut peak GPU
  memory to 2 GB.
- The scoring script has the same memory cap and prints its progress.
- On 1,500 pairs the new scores match the earlier ones to within 0.00001.

The first fix treated the script that failed, not every script that could fail
the same way.

## Still open

GPU clocks also stayed low during runs that did fit in memory. We have not found
out why, so training times in this repository are not a hardware benchmark.
