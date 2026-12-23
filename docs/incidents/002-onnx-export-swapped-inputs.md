# 002: The exported model ran fine and returned wrong scores

**Impact.** The first ONNX export scored 0.605 nDCG on a 30-query check. Random
order scores about 0.75, so the model was worse than no model. Nothing crashed.

## Investigation

1. A score below random means the ranking is actively wrong, not just noisy.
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

## Lesson

Check quality after every conversion step, not only speed. A trial run on a
throwaway model found this before any real result depended on it.
