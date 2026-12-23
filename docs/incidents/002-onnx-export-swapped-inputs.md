# 002: The exported model ran fine and returned wrong scores

**Impact.** The first ONNX export scored 0.605 nDCG on a 30-query check. The same
model in PyTorch scores 0.691 on those queries, and random order scores 0.607.
Nothing crashed.

## Investigation

1. The score was close to random order, so the model had lost most of its signal.
   Quantisation was not the cause: the unquantised export was equally bad.
2. We scored four pairs with PyTorch and with the export. They disagreed.
3. The tokenizer returns `input_ids, token_type_ids, attention_mask`. The model
   expects `input_ids, attention_mask, token_type_ids`. The export passed tensors
   by position, so the last two were swapped.
4. Swapping the two inputs in PyTorch on purpose reproduced the wrong scores:

| Pair | PyTorch | Export | PyTorch with inputs swapped |
|---|---|---|---|
| 1 | 0.947 | 0.605 | 0.605 |
| 2 | 0.384 | 0.538 | 0.538 |
| 3 | 0.800 | 0.636 | 0.636 |
| 4 | 0.291 | 0.668 | 0.668 |

Both tensors have the same shape and type, so no error was possible.

## Fix

Inputs are now passed by name. Every export is compared with PyTorch on six pairs
and stops if any score differs by more than 0.001.

## The first fix was wrong too

The new check failed on its first run, and the fix had already been pushed. This
time the export was right and PyTorch had changed. Export restores the training
flag of the module it is given. The new wrapper started in training mode, so the
model came back with dropout on. Calling `.eval()` on the wrapper solved it, and
the check now also asserts that the model is in evaluation mode.

## Lesson

Check quality after every conversion step, not only speed. A trial run on a
throwaway model found this before any real result depended on it. Run the check
before pushing, not after.
