# Python `formers.fir` API

`formers.fir` is a standard-library Python front end for defining inference
models, tracing one shape specialization, evaluating a graph and exporting
FIR text. PyTorch is optional; the FX adapter and `torch_compat` are a subset
for importing Torch-style models.

```python
from formers import fir
```

For the hand-written `.fir` format, see [FIR 1](fir.md). For exact per-surface
status and limitations, see the [coverage matrix](fir-script-coverage.md).

## 1. Trace and export

### Input specification

```python
fir.TensorSpec(shape, role="", dtype="f32")
fir.Dim(name, value=None)
```

Shapes are specialized to positive integers from config or `Dim` bindings.
Runtime roles are `token` and `position`; an empty role creates an ordinary
argument input.

```python
inputs = (
    fir.TensorSpec((1, 1), role="token"),
    fir.TensorSpec((1, 1), role="position"),
)
```

### Tracing

```python
graph = fir.trace(model, example_inputs=(), *, config=None,
                  name="scripted", optimize=True)
graph = fir.script(model, example_inputs, **kwargs)
```

`example_inputs` is a positional sequence or keyword mapping. Tensor inputs
must use `TensorSpec`; other entries are static Python values. Forward may
return a tensor or nested tuple/list/dict/ModelOutput-like values. The first
tensor becomes `graph.output`; all distinct tensors populate `graph.outputs`.
`script` is an alias for `trace`.

Trace specializes shape and static Python control flow. It does not execute
weights: `Parameter` values are checkpoint references. A runtime tensor cannot
control Python branching; use tensor operators such as `where`. `optimize=False`
preserves the unoptimized graph.

### Serialization

```python
fir.emit(graph, *, prefix=None, require_config=(), tags=False) -> str
fir.export(graph_or_module, directory, *, example_inputs=None, config=None,
           name=None, optimize=None, prefix=None, require_config=(),
           report=False, tags=False) -> Path
```

`emit` returns FIR text. `export` writes `model.fir` and `config.json`, not
checkpoint payloads. When passed a module/callable, `example_inputs` is
required and tracing is performed first. `optimize=True` optimizes a copy of
an unoptimized graph; `optimize=False` requires a raw graph. `prefix` provides
a checkpoint-name fallback. `require_config` is a sequence of keys or a
mapping of required key/value pairs. `report=True` prints graph statistics;
`tags=True` emits kernel op metadata.

## 2. Modules, parameters and state

### Base classes

```python
fir.Module
fir.Parameter(shape=None, dtype="f32", name=None, requires_grad=True)
fir.State(shape)
fir.Buffer(data=None, persistent=True)
```

`Parameter` records tensor name, shape and storage type; values always come
from the checkpoint. Assign parameters/modules to module attributes for
checkpoint-compatible traversal. `State.read()` records a persistent read;
`State.update(value, index=None, dim=0)` records a persistent write.
`Module.register_state(name, shape)` registers state. A `Buffer` registers a
constant tensor. Modules start in inference/eval mode; `train()` and `eval()`
change the static training flag.

### Built-in modules

| Public API | Notes |
|---|---|
| `Linear(in_features,out_features,name=None,bias=True,dtype="f32",layout=None)` | `io` is `[in,out]`; `oi` is `[out,in]` and f32-only |
| `Embedding(count,width,name=None,padding_idx=None)` | Lookup; `.project(x)` shares the table as a transposed head |
| `LayerNorm(width,name=None,eps=None,elementwise_affine=True,bias=True)` | Normalizes final dimensions |
| `RMSNorm(width,eps=1e-6,name=None,elementwise_affine=True)` | RMS normalization |
| `Conv1d(in_channels,out_channels,kernel_size,groups=1,bias=True)` | Causal stride-one NCL convolution |
| `Dropout(p=0.5,inplace=False)` | Identity in eval; training RNG is unsupported |
| `Identity`, `GELU` | Identity and GELU modules |
| `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`, `Sequential` | Static module containers |

Functional APIs: `embedding`, `layer_norm`, `rms_norm`, `causal_conv1d`.

## 3. Tensor functions

The package re-exports the following tensor surface from `formers.fir.tensor`.
The Tensor methods and `torch_compat` counterparts are also available where
noted by the coverage matrix.

### Creation and metadata

```python
tensor(data, dtype=None, device=None, requires_grad=False)
zeros, ones, full, zeros_like, ones_like, full_like, eye, arange
tril, triu
static_values(x)
```

`TensorSpec`, `Dim`, `ProxyTensor`, `Size`, `Device`, `Unsupported`, `tensor`
and `static_values` are public. Constant tensor `.tolist()`/`.item()` work at
trace time; runtime values do not expose payloads.

### Arithmetic and activation

Operators include add/subtract/multiply/divide/power, negation, comparisons,
boolean mask operations and broadcasting. Exported functions:

```text
maximum minimum clamp
abs neg relu silu gelu gelu_new tanh sigmoid softplus
exp log sqrt rsqrt sin cos
```

### Shape, views and indexing

```text
reshape transpose permute chunk split cat stack where masked_fill
arange index_select gather flip roll outer repeat_interleave
```

`ProxyTensor` also supports indexing, `view`, `flatten`, `unsqueeze`,
`squeeze`, `expand`, `unbind`, shape/size/numel metadata and common in-place
Torch-style spellings (implemented by proxy rebinding, not mutation through
views).

### Reduction and composition

```text
sum mean max min amax amin argmax argmin var std logsumexp
matmul softmax log_softmax cumsum scan einsum
rotary_embedding scaled_dot_product_attention
```

The public top-level tensor API also includes `tensor`, `reshape`, `transpose`,
`permute`, `chunk`, `split`, `cat`, `stack`, `where`, `masked_fill`, `arange`,
`zeros`, `ones`, `full`, `zeros_like`, `ones_like`, `full_like`, `eye`, `tril`,
`triu`, `flip`, `roll`, `outer`, `repeat_interleave`, `index_select`, `gather`,
`static_values`, `maximum`, `minimum`, `clamp`, `abs`, `neg`, `relu`, `silu`,
`gelu`, `gelu_new`, `tanh`, `sigmoid`, `softplus`, `exp`, `log`, `sqrt`,
`rsqrt`, `sin` and `cos`.

Key signatures:

```python
fir.sum(x, dim=None, keepdim=False, dtype=None)
fir.mean(x, dim=None, keepdim=False, dtype=None)
fir.max(x, dim=None, keepdim=False, *, out=None)
fir.min(x, dim=None, keepdim=False, *, out=None)
fir.amax(x, dim=(), keepdim=False)
fir.amin(x, dim=(), keepdim=False)
fir.argmax(x, dim=None, keepdim=False)
fir.argmin(x, dim=None, keepdim=False)
fir.var(x, dim=None, unbiased=None, keepdim=False, *, correction=None)
fir.std(x, dim=None, unbiased=None, keepdim=False, *, correction=None)
fir.logsumexp(x, dim, keepdim=False)
fir.scan(step, xs, initial, dim=0)
fir.rotary_embedding(x, position, base=10000.0)
fir.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
                                is_causal=False, scale=None, enable_gqa=False)
```

`scan` statically unrolls `step` over `xs`. `scaled_dot_product_attention`
rejects nonzero dropout for inference.

## 4. Dtypes

```python
float32, float16, bfloat16, float64
int64, int32, int16, int8, uint8, bool_
finfo(dtype), iinfo(dtype), promote_types(a, b)
```

Dtypes are metadata; FIR compute values are f32. Integers are exact only below
`2^24`; bool uses 0/1 values. Half types do not imply f16/bf16 rounding in
reference execution. The runtime checkpoint loader's supported source formats
are described in the coverage matrix and runner docs.

## 5. Evaluation, optimization and reporting

```python
fir.evaluate(graph, inputs, parameters=None, states=None,
             return_states=False, all_outputs=False)
fir.random_parameters(graph, seed=0, scale=0.2)
fir.compare_graphs(original, optimized, input_steps, parameters=None,
                   rel_tol=1e-6, abs_tol=1e-7)
fir.FirModel(path_or_text, config=None, weights=None)
fir.report(text, graph=None, config=None)
fir.fir_stats(text, config=None)
```

`FirModel.step(token)` runs one decode step in the Python FIR VM; position is
maintained internally. `FirModel.reset()` resets the position counter only;
it does not clear arena buffers or persistent state.
`compare_graphs` compares raw and optimized reference results.

The public low-level graph records are `Graph`, `Node`, `Value` and `Weight`.
`Graph` stores `name`, `config`, `values`, `nodes`, `output`, `outputs`,
`symbols`, `passes` and `hints`. `Node` stores `op`, `inputs`, `output`,
`attrs`, `scope`, optional extra outputs and state writes. `Value` describes
shape, dtype, role, constant, checkpoint weight or persistent state;
`Weight` describes checkpoint name, shape and dtype.

Graph passes:

```text
eliminate_dead_code constant_fold common_subexpressions fold_views select_q4
deduplicate_kernels optimize_graph PASSES
```

Pattern APIs include `fuse_attention`, `fuse_rotary_attention`,
`push_slice_into_conv`, `fuse_conv_state`, `fuse_pointwise`,
`fuse_state_update_reduction`, `fuse_reduction_prologue`, `fuse_norms`,
`refuse_norms`, `refuse_linear`, `refuse_rotary`, `refuse_activations` and
`refuse_additive_masks`.

## 6. Custom operations

```python
fir.register_op(name, *, reference, lower, replace=False)
fir.register_tree_op(kind, emit)
fir.custom_op(name, inputs, shape, attrs=None, dtype="f32")
```

`reference(inputs, shapes, out_shape, attrs)` returns flat output values.
`lower(emission, node, ctx, kernel)` emits VM instructions and returns
`(kernel_family, thread_expression)`. `custom_op` records one node on the
active trace; its operation must already be registered.

## 7. Torch/FX compatibility

```python
fir.from_torch(module, example_inputs, *, config=None,
               name="from_torch", optimize=True)
fir.torch_compat
fir.torch
```

`from_torch` replays an FX graph against the `torch_compat` namespace; it does
not require importing PyTorch for fake/compatible FX objects. The adapter
supports a subset of Tensor, `torch.nn`, `torch.nn.functional` and selected
Transformers/cache classes. It is not a general PyTorch implementation:
autograd, training, RNG, many losses, dynamic `torch.export` signatures,
complex tensors, sparse ops and multimodal runner inputs are outside the
contract.

## 8. Known constraints and coverage

- Decode ABI is batch 1 with token and position inputs and a logits output.
- Dimensions are concrete at trace time; symbolic sequence/batch lengths are
  not supported.
- Data-dependent Python control flow and runtime loops are not captured.
- `fir.scan` is unrolled during tracing.
- Multiple outputs can be evaluated in Python, but runner export uses one
  logits output.
- Sampling runs on the host; FIR has no RNG/top-k sampling contract.
- Check [coverage](fir-script-coverage.md) for per-operation support and
  blockers. The ATen inventory is at
  [fir-script-aten-coverage.md](fir-script-aten-coverage.md).

## 9. Minimal example

```python
from formers import fir

class TinyLM(fir.Module):
    def __init__(self):
        super().__init__()
        self.embed = fir.Embedding(16, 4, "embed")
        self.norm = fir.RMSNorm(4, eps=1e-5, name="norm")
        self.head = fir.Linear(4, 16, "head")

    def forward(self, token, position):
        del position
        return self.head(self.norm(self.embed(token)))

graph = fir.trace(
    TinyLM(),
    (fir.TensorSpec((1, 1), "token"), fir.TensorSpec((1, 1), "position")),
    config={"model_type": "tiny", "vocab_size": 16, "n_positions": 128},
    name="tiny_lm",
)
fir.export(graph, "models/tiny_lm")
```
