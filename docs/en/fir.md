# FIR 1: Hand-written model format

FIR (Formers Intermediate Representation) is a text format for inference graphs.
A model file declares tensors, weights, kernels and an ordered graph. The
`formers-cli` runner can execute a self-contained FIR graph without
model-specific code.

This document describes the runner contract in this repository. For the Python
tracer/export API, see [FIR Python API](fir-script.md).

## 1. Build, validate and run

```sh
make
./formers-cli --fir-check models/my-model/model.fir
./formers-cli --models models/my-model \
  --fir models/my-model/model.fir --raw -p "Hello" -n 32 --temp 0 --backend cpu
```

The model directory normally contains `model.fir`, `config.json`,
`model.safetensors` and `tokenizer.json`. `--fir-check` parses the graph,
resolves kernels and builds programs without loading weight payloads.

## 2. File structure

```text
fir 1
model tiny
config config.json
runtime graph
layout script
```

Declarations are line-oriented; `#` starts a comment outside kernel bodies.
The first required declarations are the FIR version and model name.

| Declaration | Contract |
|---|---|
| `fir 1` | Required format version |
| `model NAME` | Model identifier |
| `config PATH` | Config path relative to the FIR file |
| `runtime graph` | Required by the generic graph runner |
| `layout classic|script` | Select classic/native or script kernel conventions; default is `classic` |
| `script_abi 1|2` | Script ABI version; ABI 2 enables resident Q4 |
| `prefix NAME` | Checkpoint tensor-name fallback |
| `epsilon CONFIG_KEY` | Read normalization epsilon from config |

`config` defaults to `config.json` beside the FIR file. A CLI config override
can replace it.

## 3. Symbols and requirements

Positive integer values from the config become symbols. Define aliases or
integer expressions with `sym`:

```text
sym hidden = d_model
sym inter = hidden * 4
sym head_dim = hidden / n_head
require config model_type llama
require sym vocab_size = vocab
require sym inter = hidden * 4
```

Expressions support `+`, `-`, `*`, integer `/` and parentheses. `require config`
checks a key when present; `require sym` checks equality. A script graph can
declare a runtime feature:

```text
require feature resident_q4
```

Recognized features are `weights_bf16`, `weights_f16`, `resident_q4` and
`codestral_resident`. `resident_q4` requires ABI 2.

## 4. Buffers, weights and initialization

Activation buffers hold `f32` values:

```text
buf token f32 1 input:token
buf position f32 1 input:position
buf hidden f32 hidden per_layer
buf logits f32 vocab output:logits
```

`COUNT` accepts a symbol or integer expression. `per_layer` allocates an
instance for each layer inside `repeat layers`. Runtime graph roles are
`input:token`, `input:position` and `output:logits`; decode uses batch 1 and
exports one logits output.

Weights name the corresponding checkpoint tensor and shape:

```text
weight embed f32 model.embed.weight tensor [vocab,hidden]
weight fc q4 model.fc.weight tensor [hidden,inter]
```

Supported storage types include `f32`, `q4`, `q4t`, `q4bN`, `q4rN`, `f32a`,
`fp4km` and `raw`. The script layout gates script-specific formats. `q4rN`
needs script ABI 2 and the `resident_q4` feature. Q4 is produced by the runner
from supported f32 checkpoint tensors; this format is not a loader for GPTQ,
AWQ or FP8 checkpoint formats.

Initializers:

```text
init buffer checkpoint BYTE_OFFSET BYTE_COUNT
init buffer trace.data BYTE_OFFSET BYTE_COUNT
initzero buffer
initnative buffer NATIVE_SOURCE
initwords buffer 00000000 3f800000
```

`initnative`/`initzero` are restricted to the Codestral resident contract.
`initwords` contains exactly one 8-digit hexadecimal word per buffer element.

An activation view uses float-word offsets:

```text
view q_head q 0 head_dim
```

The view must be a positive-length range inside its base buffer and cannot
refer to another view.

## 5. Repeated layers

```text
repeat layers
node norm builtin rms_norm hidden norm_weight -> hidden_norm
node attn micro script.attention hidden_norm q k v -> attn_out
endrepeat
```

Buffers marked `per_layer` have a distinct allocation per iteration. Weight
names may use `{i}` to select a layer-indexed checkpoint tensor. FIR supports
one homogeneous repeat scope per file. Heterogeneous stacks should be unrolled
or split into separate graphs.

## 6. VM kernels

```text
kernel script.copy in=1 out=1 threads=out0.size tg=1 tgbytes=16
  rtou 0 0
  uloadf32 1 0 @in0
  ustoref32 1 0 @out0
endkernel
```

Kernel declarations accept:

| Option | Meaning |
|---|---|
| `in=N`, `out=N` | Number of input and output ports |
| `threads=EXPR` | Dispatch worker count |
| `tg=N`, `tgbytes=N` | Thread-group size and shared-memory bytes |
| `tag=IDENTIFIER` | Optional script-layout op metadata |
| `size=...`, `expect=...` | Slot-kernel shape constraints |
| `layout=slots`, `slots=...` | Slot-based buffer ABI |
| `rows=BLOCK:THREADS` | Row-oriented partial launch contract |

Kernel expressions support arithmetic, symbols, buffer sizes such as
`out0.size`, and buffer addresses such as `@in0`. `R0` starts as the thread
index. The Python FIR VM rounds float results to f32; the native runner checks
memory bindings and dispatch geometry. A VM dispatch is bounded to `2^24`
steps.

The Python VM instruction set includes:

| Mnemonic | Operation |
|---|---|
| `nop`, `forbegin`, `forend`, `ifbegin`, `ifend` | Control flow |
| `add`, `sub`, `mul`, `div`, `fma`, `cmplt` | Float arithmetic/comparison |
| `uadd`, `umul`, `uconst`, `uaddk`, `umulk`, `uandk`, `ushrk`, `ushlk` | 32-bit integer ops |
| `exp`, `neg`, `sigmoid`, `softplus`, `rsqrt`, `rtou`, `utor` | Unary conversions/functions |
| `uloadf32`, `ustoref32` | Memory access |
| `addconst`, `mulconst`, `loadconstf32` | Float constant operations |

The native VM also supports backend/thread-group instructions not interpreted
by the Python VM. Validate such kernels with `formers-cli --fir-check`.

## 7. Graph nodes and built-in operations

```text
node NAME KIND OP INPUTS -> OUTPUTS
```

Every port names a declared buffer. Node kinds:

| Kind | Purpose |
|---|---|
| `micro` | A file-defined or registered micro-kernel |
| `builtin` | Framework-provided builder |
| `ext` | Registered external operation |
| `session` | Native session operation, typically emitted by `firlift` |

Generic resident graph externals:

| Operation | Inputs | Contract |
|---|---|---|
| `fir.embedding` | indices, matrix weight | Matrix `[vocab,width]`; token or position role |
| `fir.linear` | activation, weight `[in,out]` | Last activation dimension is `in` |
| `fir.linear_t` | activation, weight `[out,in]` | Last activation dimension is `in`; used by transposed heads |

Classic/native registries add operations for their model ABI, including
`m3.gemv_q4`, `m3.embedding`, `m3.prepare`, `m3.ssm_step`, `m3.carry` and
`m3.silu_mul`. These require their declared native buffer names and dimensions.

## 8. Multi-row phases

Script graphs may declare prefill and decode regions:

```text
phase prefill rows=512 logits=prefill_logits
phase decode
```

`phase NAME rows=N` declares a multi-row phase. `logits=BUFFER` stores
`rows*vocab` outputs. `last=BUFFER` stores the final row's logits.
`partial` permits a phase to run fewer than its declared rows. `phase decode`
marks the single-token decode region. A phase remains active until the next
phase declaration.

## 9. Validation and example

The parser and runner reject invalid declarations, unresolved symbols,
duplicate names, bad shapes, unsupported dtypes, unknown node kinds/operations,
wrong arity, unclosed scopes and incompatible external shapes.

```text
fir 1
model tiny
config config.json
runtime graph
layout script
sym layers = 1
sym positions = n_positions
sym vocab = vocab_size
sym hidden = 4
buf token f32 1 input:token
buf position f32 1 input:position
weight embed_weight f32 embed.weight tensor [vocab,hidden]
weight head_weight f32 head.weight tensor [hidden,vocab]
buf hidden_out f32 hidden
buf logits f32 vocab output:logits
node lookup ext fir.embedding token embed_weight -> hidden_out
node head ext fir.linear hidden_out head_weight -> logits
```

The config needs `vocab_size`; the embedding is `[vocab,hidden]` and the head
is `[hidden,vocab]`.
