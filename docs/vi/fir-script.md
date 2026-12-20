# FIR Python Script API

`formers.fir` là stdlib-only front end để viết model theo kiểu PyTorch, trace một graph inference, validate bằng reference evaluator và export `model.fir`.

```python
import formers.fir as fir
```

Không cần PyTorch để dùng API core. `from_torch` và `torch_compat` là adapter tùy chọn.

## 1. Trace và export

### `TensorSpec`

```python
fir.TensorSpec(shape, role="", dtype="f32")
```

- `shape`: tuple kích thước hoặc một chiều.
- `role`: `""`, `"token"` hoặc `"position"`.
- `dtype`: dtype FIR.
- `Dim("name", value)` tạo symbolic config dimension.

```python
inputs = (
    fir.TensorSpec((1, 1), "token"),
    fir.TensorSpec((1, 1), "position"),
)
```

### `trace`

```python
graph = fir.trace(model, example_inputs, *, config=None,
                  name="scripted", optimize=True)
```

- `example_inputs` là tuple/list positional hoặc dict keyword.
- Tracing chỉ gồm static control flow; tensor boolean/comparison phụ thuộc runtime phải dùng `where`.
- Một trace có ít nhất một `TensorSpec`.
- Forward có thể trả tensor hoặc nested `tuple/list/dict/ModelOutput` của tensor.
- `graph.output` là output đầu tiên; `graph.outputs` chứa mọi tensor output.
- `optimize=False` giữ graph raw.

`fir.script(...)` là alias của `trace(...)`, dùng để ghi rõ model được script.

### `export`

```python
path = fir.export(
    graph_or_module,
    directory,
    *,
    example_inputs=None,
    config=None,
    name=None,
    optimize=None,
    prefix=None,
    require_config=(),
    report=False,
    tags=False,
)
```

- Khi truyền `Graph`, ghi `model.fir` và `config.json`.
- Khi truyền Module/callable, bắt buộc `example_inputs`.
- `optimize=True` optimize một copy của graph.
- `optimize=False` bắt buộc graph raw.
- `prefix` là fallback checkpoint name.
- `require_config` nhận tuple config keys hoặc mapping `{key: value}`.
- `report=True` in thống kê graph.
- `tags=True` ghi op tag vào kernel header.

Không export checkpoint tensor payload; weight được chạy qua tên tensor khi loader nạp model.

### `emit`

```python
text = fir.emit(graph, prefix=None, require_config=(), tags=False)
```

Chỉ serialize text, không tạo file.

## 2. Module API

### Base

```python
fir.Module
fir.Parameter(shape, dtype="f32", name=None, requires_grad=True)
fir.State(shape)
fir.Buffer(data=None, persistent=True)
```

- `Parameter` mô tả weight shape; payload không đọc khi trace.
- `State(shape).read()` đọc state hiện tại.
- `State(shape).update(value, index=None, dim=0)` ghi state.
- `Buffer` đăng ký một constant tensor attribute.
- `register_state(name, shape)` tạo state trên module.
- `train()` bật branch training; FIR inference nên dùng `eval()`.

### Modules

| API | Chức năng |
|---|---|
| `Linear(in_features, out_features, name=None, bias=True, dtype="f32", layout=None)` | Linear `[in,out]` khi `io`; `[out,in]` khi `oi` |
| `Embedding(count, width, name=None, padding_idx=None)` | Lookup embedding |
| `Embedding.project(x)` | Tied lm-head dưới dạng transpose linear |
| `LayerNorm(width, name=None, eps=None, elementwise_affine=True, bias=True)` | LayerNorm |
| `RMSNorm(width, eps=1e-6, name=None, elementwise_affine=True)` | RMSNorm |
| `Conv1d(in_channels, out_channels, kernel_size, groups=1, bias=True)` | Causal NCL convolution |
| `Dropout(p=0.5, inplace=False)` | Identity ở eval; training dropout cần RNG nên báo `Unsupported` |
| `Identity(*args, **kwargs)` | Trả input |
| `GELU()` | GELU approximate mặc định |
| `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict` | Torch-style containers |
| `Sequential(*modules)` | Gọi modules theo thứ tự |

Functional tương đương:

```python
fir.embedding(index, weight)
fir.layer_norm(x, normalized_shape, weight=None, bias=None, eps=None)
fir.rms_norm(x, normalized_shape, weight=None, eps=None)
fir.causal_conv1d(x, weight, bias=None, groups=1)
```

## 3. Tensor API

### Creation

```python
fir.tensor(data, dtype=None, device=None, requires_grad=False)
fir.zeros(shape, dtype=None, device=None)
fir.ones(shape, dtype=None, device=None)
fir.full(shape, fill_value, dtype=None, device=None)
fir.zeros_like(x, dtype=None)
fir.ones_like(x, dtype=None)
fir.full_like(x, fill_value, dtype=None)
fir.eye(n, m=None, dtype=None)
fir.arange(start=0, end=None, step=1, dtype=None)
fir.tril(x, diagonal=0)
fir.triu(x, diagonal=0)
```

Constant và eager tensor cũng hoạt động outside trace.

### Shape và indexing

`reshape`, `view`, `transpose`, `permute`, `T`, `unsqueeze`, `squeeze`, `expand`,
`contiguous`, `flatten`, `unbind`, `split`, `chunk`, `cat`, `stack`, `where`,
`masked_fill`, `flip`, `roll`, `index_select`, `gather`.

Python indexing hỗ trợ integer, slice, `None`, `Ellipsis`, negative step, boolean mask
và index tensor khi index là constant hoặc miền dữ liệu đủ static.

### Arithmetic and activation

Phép toán: `+`, `-`, `*`, `/`, `**`, unary `-`, comparison `== != < <= > >=`,
bitwise mask `& | ^ ~`, `add/sub/mul/div`, `clamp`, `maximum`, `minimum`.

Unary functions:

```python
fir.exp, fir.log, fir.sqrt, fir.rsqrt
fir.sin, fir.cos, fir.tanh, fir.sigmoid
fir.abs, fir.neg, fir.silu, fir.relu
fir.gelu, fir.gelu_new, fir.softplus
```

Tương đương method thường dùng: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`,
`.sigmoid()`, `.silu()`, `.gelu()`, `.relu()`, `.clamp()`.

### Reduction

```python
fir.sum(x, dim=None, keepdim=False)
fir.mean(x, dim=None, keepdim=False)
fir.max(x, dim=None, keepdim=False, *, out=None)
fir.min(x, dim=None, keepdim=False, *, out=None)
fir.amax(x, dim=(), keepdim=False)
fir.amin(x, dim=(), keepdim=False)
fir.argmax(x, dim=None, keepdim=False)
fir.argmin(x, dim=None, keepdim=False)
fir.var(x, dim=None, unbiased=None, keepdim=False, *, correction=None)
fir.std(x, dim=None, unbiased=None, keepdim=False, *, correction=None)
fir.logsumexp(x, dim, keepdim=False)
```

`max/min/amax/amin/argmax/argmin` trong tensor API có thể trả named tuple
`values/indices`.

### Tensor composition

```python
fir.matmul(a, b)
fir.einsum(equation, *operands)
fir.outer(a, b)
fir.repeat_interleave(x, repeats, dim=None, *, output_size=None)
fir.softmax(x, dim=-1, dtype=None)
fir.log_softmax(x, dim=-1, dtype=None)
fir.cumsum(x, dim=0, dtype=None)
fir.scan(step, xs, initial, dim=0)
fir.rotary_embedding(x, position, base=10000.0)
fir.scaled_dot_product_attention(query, key, value, attn_mask=None,
                                  dropout_p=0.0, is_causal=False, scale=None)
```

`scan` áp dụng callable `step` qua dimension của `xs`, bắt đầu từ `initial`;
tracing unroll từng bước. `rotary_embedding` dùng RoPE mặc định với `base`.
`scaled_dot_product_attention` từ chối `dropout_p > 0`. Attention prefill có
thể evaluate, còn export decode phụ thuộc pattern/fusion.

### Static helpers

```python
fir.static_values(x)
```

`tolist()` và `item()` chỉ hoạt động khi tensor constant/static. Runtime tensor không thể dùng trong Python `if`, `while`, slicing dynamic hoặc `len`.

## 4. Dtype

```python
fir.float32, fir.float16, fir.bfloat16, fir.float64
fir.int64, fir.int32, fir.int16, fir.int8, fir.uint8, fir.bool_
fir.finfo(dtype)
fir.iinfo(dtype)
fir.promote_types(a, b)
```

FIR compute lưu giá trị f32. Dtype flags là torch-compatible metadata:

- Integer chỉ chính xác dưới `2^24`.
- Runtime integer division/overflow không có contract đầy đủ.
- bool là 0/1 f32.
- BF16/F16 compute không dùng half rounding trong reference.
- Loader safetensors hiện yêu cầu weight F32; checkpoint BF16/F16 bị từ chối.

## 5. Reference và validation

```python
fir.evaluate(graph, inputs, parameters=None, states=None,
             return_states=False, all_outputs=False)
fir.random_parameters(graph, seed=0, scale=0.2)
fir.compare_graphs(original, optimized, input_steps,
                   parameters=None, rel_tol=1e-6, abs_tol=1e-7)
fir.report(text, graph=None, config=None)
fir.fir_stats(text, config=None)
fir.FirModel(path_or_text, config=None, weights=None)
```

`compare_graphs` là numeric conformance check giữa graph reference và graph optimized.
`FirModel.step(token)` thực thi một bước decode trên Python VM; model quản lý vị
trí hiện tại nội bộ. `FirModel.reset()` chỉ đặt lại bộ đếm vị trí, không xóa
arena buffer hoặc persistent state.
Các record graph mức thấp được export là `Graph`, `Node`, `Value`, `Weight`.
`Graph` giữ `name`, `config`, `values`, `nodes`, `output`, `outputs`, `symbols`,
`passes`, `hints`. `Node` mô tả op, input/output, thuộc tính, scope và state
write; `Value` mô tả shape/dtype/role cùng constant, weight hoặc state;
`Weight` lưu tên tensor checkpoint, shape và dtype.

## 6. Graph optimization

```python
fir.optimize_graph(graph)
fir.eliminate_dead_code(graph)
fir.constant_fold(graph)
fir.common_subexpressions(graph)
fir.fold_views(graph)
fir.select_q4(graph)
fir.deduplicate_kernels(graph)
```

Optimization names:

```python
fir.PASSES
```

Pattern/refusion APIs:

```python
fir.fuse_attention(graph)
fir.fuse_rotary_attention(graph)
fir.push_slice_into_conv(graph)
fir.fuse_conv_state(graph)
fir.fuse_pointwise(graph)
fir.fuse_state_update_reduction(graph)
fir.fuse_reduction_prologue(graph)
fir.fuse_norms(graph)

fir.refuse_norms(graph)
fir.refuse_linear(graph)
fir.refuse_rotary(graph)
fir.refuse_activations(graph)
fir.refuse_additive_masks(graph)
```

## 7. Custom operation

```python
fir.register_op(
    "name",
    reference=reference,
    lower=lower,
    replace=False,
)

fir.register_tree_op(kind, emitter)

y = fir.custom_op(
    "name",
    inputs=(x, y),
    shape=(...),
    attrs={"key": value},
    dtype="f32",
)
```

`reference(inputs, shapes, out_shape, attrs)` nhận flat list và trả flat output.
`lower(emission, node, ctx, kernel)` nhận codegen context và trả `(family, threads)`.

## 8. Torch adapter

```python
graph = fir.from_torch(module, example_inputs, *, config=None,
                       name="from_torch", optimize=True)
```

Adapter replay FX graph bằng `fir.torch_compat`; PyTorch không được import khi fake FX object được dùng. `torch.export.ExportedProgram` không được đọc graph signature đầy đủ.

`fir.torch_compat` và `fir.torch` cung cấp một subset của namespace `torch`,
`torch.nn` và `torch.nn.functional`:

- Tensor creation, indexing, shape và arithmetic.
- `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.RMSNorm`, `nn.Conv1d`,
  `nn.Dropout`, activation modules.
- `F.linear`, `F.embedding`, `F.layer_norm`, `F.rms_norm`,
  `F.scaled_dot_product_attention`, `F.conv1d`.
- Transformers-compatible `StaticCache`, `NewGELUActivation`, `ACT2FN`.

Adapter không hỗ trợ toàn bộ PyTorch autograd, training, RNG, loss, encoder-decoder
hoặc sparse/distributed tensor.

## 9. Coverage và giới hạn

Trước khi viết model mới, xem [`fir-script-coverage.md`](fir-script-coverage.md).
Trạng thái API:

- `supported`: có lowering native/first-class.
- `pattern`: có pattern/fusion/refusion.
- `generic`: có thể trace hoặc compose bằng primitive.
- `unsupported`: chưa có lowering và sẽ raise `Unsupported` hoặc lowering error.

Giới hạn quan trọng:

- Decode ABI batch 1, scalar token/position input, logits output.
- Không symbolic sequence length; shapes concrete tại trace time.
- Không data-dependent control flow.
- Không loop runtime; `for`/list model Python được unroll khi tracing.
- Không autograd/inference loss.
- Không top-k sampling in-graph; sampling nằm trên host runner.
- Q4 chỉ là resident weight path cho `[in,out]`/`linear_t`; không tự convert GPTQ/AWQ/FP8.

## 10. Ví dụ đầu tiên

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
        x = self.embed(token)
        x = self.norm(x)
        return self.head(x)


model = TinyLM()
inputs = (
    fir.TensorSpec((1, 1), role="token"),
    fir.TensorSpec((1, 1), role="position"),
)
config = {
    "model_type": "tiny",
    "vocab_size": 16,
    "n_positions": 128,
}

graph = fir.trace(model, inputs, config=config, name="tiny_lm")
path = fir.export(graph, "models/tiny_lm", report=True)
print(path)
```
