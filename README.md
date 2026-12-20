# formers.n

Documentation: [English](docs/en/README.md) · [Tiếng Việt](docs/vi/README.md).

A llama.cpp-style inference framework written in **BybyLang** (`.bybylang`, compiled ahead
of time to Nim) on top of nimformers. One command, `formers-cli`, detects the model in
`--models` and runs DeepSeek/Llama, Codestral (Mamba-2), Mamba-3 SISO, or any self-contained FIR graph model (`model.fir` with `runtime graph`), with optional
Mamba LoRA/Linear++ checkpoints.

The Llama path runs **exactly what `nim_inference.nim` runs**:
`newLlamaLConfig` (every size read from `config.json`) → `newLlamaModelL` →
`loadLlamaWeightsL` (mmap, Q4 kept packed) → `uploadAllResidentWeights` (zero-copy resident
Q4 + autotune) → `forwardStep` (decode with every layer in one GPU session, automatic
fallback, thermal yield). A single prompt calls `nim_inference.generate` itself; with
`--temp 0`, `formers-cli` produces the same tokens as `./nim_inference`. Chat steps the same
`forwardStep` over one KV cache kept across turns.

The Mamba-2 path imports the Mamba-2/Linear++ blocks and GPU kernels (`jamba_hybrid`,
`lora`, `infer_lora.forwardPrefillBatch`), the `.nimq`/`.bin` loaders and the tokenizer.
Everything else is formers.n's own, with sizes taken from `config.json`: model assembly,
LoRA loading, sampler, generation loop.

The Mamba-3 SISO path reuses `test/mamba3`'s quantized base/LoRA loader, recurrent GPU
runtime and tokenizer/generation implementation. It supports the official 187M and
1.5B SISO dimensions, one-shot generation and `-cnv` chat (chat template from the model
directory, same loop as the FIR graph models).

## Prebuilt tools

[GitHub Releases](https://github.com/byby-corp/formers.n/releases/latest) provides
archives for Linux x86-64, macOS Intel and macOS Apple Silicon, Nimble sources
and `SHA256SUMS`. Extract a native archive and add its `bin` directory to `PATH`.
It contains `formers-cli` and `firlift`. Model weights are separate.

```sh
formers-cli --fir-check examples/model.fir
docker run --rm ghcr.io/byby-corp/formers.n:0.1.0 --help
docker run --rm --entrypoint firlift ghcr.io/byby-corp/formers.n:0.1.0 --help
```

CI checks FIR validation and model detection on each platform.
To publish a new version, update `version` in `formers_n.nimble` and the numeric
`run-name` in `.github/workflows/release.yml` together. A successful build on
`main` publishes each version once to Releases and GitHub Packages.

## Install

formers.n is a Nimble package. Installing it also installs the
[nimformers-framework](https://github.com/byby-corp/nimformers-framework)
package (a Nimble dependency), and the sources import it exactly as an
application would after `nimble install nimformers`:

```sh
nimble install https://github.com/byby-corp/formers.n@#head
formers-cli --models <dir> --detect-only      # installed into ~/.nimble/bin
```

From a checkout:

```sh
git clone https://github.com/byby-corp/formers.n
cd formers.n
nimble install          # installs nimformers, builds formers-cli and firlift
# or, to build in place:
make                    # needs nimformers installed (`nimble path nimformers`)
```

`make` resolves the framework with `nimble path nimformers` and passes the
matching `--path` flags to Nim and to the BybyLang compiler, which it builds
from the installed package (`build/bybylang`). Set `NIMFORMERS_DIR=<dir>` to
use another directory with the same layout, for example a framework checkout.
Tests that read downloaded models take their root from `FORMERS_MODELS_ROOT`
(a directory containing `test/codestral/models` and so on).

## FIR (model-side IR)

`--fir <file.fir>` makes the Mamba-3 resident path take its micro-kernel programs from a
FIR file (`models/mamba3-1.5b/model.fir`) through a registry, instead of the built-in
builders; output is identical. `--fir-check <file.fir>` resolves every kernel name and
builds every micro program without loading weights. Manual FIR and Python API:
[`docs/en/fir.md`](docs/en/fir.md) and [`docs/en/fir-script.md`](docs/en/fir-script.md)
([bản tiếng Việt](docs/vi/fir.md), [Python FIR API tiếng Việt](docs/vi/fir-script.md)).
Tests: `make fir-test`.

`make` builds the runner and `firlift/firlift`.
`make firlift` rebuilds the lifter. `firlift --run` records a native run in memory
and lifts the selected operations to `model.fir`. The resulting graph can use
native session calls and raw VM programs. See [FIR from a core trace](https://github.com/byby-corp/nimformers-framework/blob/main/docs/en/fir-script-lift.md).

[Codestral FIR on Vulkan](https://github.com/byby-corp/nimformers-framework/blob/main/docs/en/fir-script-lift.md#codestral-on-vulkan)
records a single prompt with merged LoRA. Replay opens the original `.nimq`
and adapter, merges LoRA at startup and uses the graph's recorded prefill widths.
Pass the lifted `model.fir` with `--fir`, its `config.json` with `--config`,
and the original tokenizer directory with `--tokenizer`.
The [`fir-lift-test` target](Makefile) exercises the recorder and lifter on small fixtures.

## Layout

```
formers.n/
├── formers_n.nimble, Makefile   # install / build; the Makefile finds nimformers with `nimble path`
├── nim.cfg                      # flags for the generated Nim
├── src/
│   ├── formers_cli.bybylang     # entry: options -> detect -> router
│   └── formers/
│       ├── cli/options.bybylang       # llama.cpp-style flags
│       ├── io/headers.bybylang        # .nimq / LoRA .bin header readers (payloads skipped)
│       ├── io/model_files.bybylang    # finds .nimq, config.json, tokenizer, LoRA in --models
│       ├── arch/detect.bybylang       # architecture detection + cross-checked sizes
│       ├── sampling/sampler.bybylang  # temp / top-p / min-p / repeat penalty
│       ├── runtime/signals.bybylang   # Ctrl+C, tok/s in the window title
│       ├── runtime/console.bybylang   # "> " chat input
│       ├── models/llama.bybylang      # Llama runner (nim_inference's own functions)
│       ├── models/mamba2.bybylang     # Mamba-2 base / LoRA / Linear++ runner
│       ├── models/mamba3.bybylang     # Mamba-3 SISO base / LoRA / Linear++ runner
│       ├── ir/                        # FIR: parser, types, kernel registry (fir_*.bybylang)
│       └── router.bybylang            # detection -> runner (false when unsupported)
└── tests/
    ├── test_detect.bybylang     # fake configs/tensors + real headers, no weights loaded
    ├── test_fir.bybylang        # FIR parse/registry + Mamba-3 kernels on the CPU interpreter
    └── make_tiny_llama.bybylang # random 2-layer Llama for a GPU smoke test
```

## Python API

The standard-library Python 3.9+ `formers` package in [`python/`](python/) invokes
`formers-cli`. Build the CLI and put the package on the import path:

```sh
make
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
```

```python
from formers import Model

model = Model("path/to/models", backend="auto")
text = model.generate("Explain a hash table", max_tokens=128)
with model.chat() as chat:
    reply = chat.send("Hello")
```

Pass `cli_path=` or set `FORMERS_CLI` to select the executable. Keyword options
forward to CLI flags, so `ctx_size=512` passes `--ctx-size 512` and
`no_progress=True` passes `--no-progress`. The `env` mapping sets variables in
each subprocess and removes inherited variables for keys set to `None`.

- `Model.detect()` returns the `--detect-only` report without running inference.
- `formers.check_fir(path, cli_path=None, fir_f32=False)` runs `--fir-check`
  and returns the validation summary without loading weights.
- `Model.lift_fir(prompt, out_dir, config=..., weights=...)` starts the native
  CLI through `firlift --run` and returns the path to `model.fir`.
- `Model.generate(..., stream=True)` yields stdout lines. Both generation modes
  accept `stderr_callback` for diagnostics, including throughput lines.
- `Model.generate_ids(prompt_ids, ...)` maps FIR `--prompt-ids` to a list of
  generated IDs. Use it with a graph that accepts token IDs and the default
  quiet CLI logging.
- `Model.chat()` keeps the CLI process alive across turns. Use it as a context
  manager and call `chat.send(message)` for each reply.

### Codestral resident FIR from Python

Pass the original Hugging Face config, base checkpoint, tokenizer and LoRA to
the native run. The core recorder keeps the Codestral trace in memory with
upload capture disabled. The replay CLI applies the same prompt template and
tokenizer and accepts prompts of the recorded token count.

```python
from formers import Model

prompt = "Write a typed Python function to check whether a string is a palindrome."
models_dir = "test/codestral/models"
native_config = "test/codestral/models/hf/config.json"
options = dict(
    model="test/codestral/models/codestral_mamba_only.nimq",
    lora="test/codestral/models/jamba_parallel_lora.bin",
    tokenizer="test/codestral/models/hf",
    backend="vulkan",
    ctx_size=512,
    repeat_penalty=1.0,
    no_progress=True,
    env={"BYBY_CODESTRAL_TOKEN_IDS": "1"},
)
native = Model(models_dir, config=native_config, **options)
fir_path = native.lift_fir(
    prompt,
    "/content/codestral-t4-fir-resident",
    config=native_config,
    weights=options["model"],
    context=512,
    log_callback=print,
)
resident = Model(models_dir, config=fir_path.with_name("config.json"), fir=fir_path, **options)
for line in resident.generate(prompt, max_tokens=200, temperature=0,
                              stream=True, stderr_callback=print):
    print(line, end="", flush=True)
```

For an existing graph, set `fir_path` to its location and reuse the prompt from
its native recording. `log_callback` receives the recorder and lifter output
after the lift completes. Use `firlift_path=` to select an executable outside
the CLI's `firlift/` directory. For interactive Codestral chat, use `native.chat()`.

Run the wrapper tests with `cd python && python3 -m unittest tests.test_formers`.
They use a fake CLI and load no weights.

### OpenAI-compatible server

Run the standard-library HTTP server with `python3 -m formers.server --models path/to/models`.
It exposes `/v1/chat/completions` and `/v1/models`:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"path/to/models","messages":[{"role":"user","content":"Hello"}]}'
```

## Detection and routing

| Tensors in the `.nimq` + `config.json` | arch | Route |
|---|---|---|
| `model.layers.N.self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, `model_type` llama/mistral | `llama` | `nim_inference.nim` |
| `backbone.layers.N.mixer.{A_log,in_proj,conv1d,dt_bias,...}`, `model_type` mamba2 | `mamba2` | Mamba-2 base (the base-Mamba path of `infer_lora.nim`) |
| Mamba-2 + LoRA `.bin` with adapters only | `mamba2+lora` | LoRA checkpoint (like `infer_lora.nim`) |
| Mamba-2 + LoRA `.bin` with P/G/A blocks (`newBlock.blockN.attn.*`) | `mamba2+linear++` | same, keeping the checkpoint's `normPreset` |
| Mamba-3 SISO tensors + official 187M or 1.5B config | `mamba3` | `test/mamba3` resident inference |
| Mamba-3 SISO + LoRA `.bin` (R/P/G blocks) | `mamba3` | `test/mamba3` inference with the checkpoint |
| F32 safetensors + `model.fir` declaring `runtime graph` | `fir` | generic FIR graph executor |
| Codestral `.nimq`, matching lifted config and `codestral_resident` FIR graph | `fir` | Vulkan graph executor with native model buffers and the recorded adapter |
| anything else (gemma, qwen2, Mamba-1, ...) | `unknown` | not run, `fmRun` returns `false`, exit 3 |

Detection checks the layer count, hidden size, head and KV-head counts, head_dim, FFN size,
vocab, the Mamba-2 `in_proj`/`conv1d` sizes, Mamba-3 SISO projection/MLP tensor shapes and the LoRA pattern/sizes against the real
shape of every tensor; any mismatch is rejected with its reason. For Llama it also checks
that `tokenizer.json` is a Hugging Face tokenizer (older `export_to_nimq.py` versions
overwrote it).

## Benchmarks

Intel Iris Plus 640 and Tesla T4 results per model: [DeepSeek Coder](https://github.com/byby-corp/nimformers-framework/blob/main/test/deepseek-inference/benchmark.md) ·
[Codestral Mamba](https://github.com/byby-corp/nimformers-framework/blob/main/test/codestral/benchmark.md) · [Mamba-3](https://github.com/byby-corp/nimformers-framework/blob/main/test/mamba3/benchmark.md) ·
[GPT-2 125M via FIR](https://github.com/byby-corp/nimformers-framework/blob/main/models/gpt2-125m/benchmark.md) · [TinyLlama](https://github.com/byby-corp/nimformers-framework/blob/main/models/tinyllama/benchmark.md)

## Usage

```bash
make            # builds formers-cli and firlift/firlift
make firlift                # builds only the lifter
make test           # detection test (no GPU, no weights loaded)
make fir-test       # FIR test (no GPU, no weights loaded)
make smoke          # tiny random Llama end to end on the GPU
```

```bash
./formers-cli --models test/deepseek-inference/models -p "Write quicksort in Python" -n 128
./formers-cli --models test/codestral/models -p "Hello" -n 60 --temp 0.7
./formers-cli --models test/codestral/models --no-lora -p "Hello"
# Mamba-3 187M + gated LoRA (one-shot; add -cnv for chat)
./formers-cli --models test/mamba3/models -m test/mamba3/models/mamba3_siso_187m.nimq --config test/mamba3/models/mamba3-siso-187m/config.json --tokenizer test/mamba3/models/mamba3-siso-187m --lora test/mamba3/models/runs/mamba3-siso-187m-gated/lora.bin -p 'Write a Python function to check if a string is a palindrome' -n 64 --temp 0.7 --backend metal

# Mamba-3 1.5B + gated LoRA
./formers-cli --models test/mamba3/models -m test/mamba3/models/mamba3_siso_1.5b.nimq --config test/mamba3/models/mamba3-siso-1.5b/config.json --tokenizer test/mamba3/models/mamba3-siso-1.5b --lora test/mamba3/models/runs/mamba3-siso-1.5b-gated/lora-g1.bin -p 'Write a Python function to check if a string is a palindrome' -n 64 --temp 0.7 --backend metal

# Inspect detection without loading weights or generating
./formers-cli --models test/mamba3/models -m test/mamba3/models/mamba3_siso_187m.nimq --config test/mamba3/models/mamba3-siso-187m/config.json --tokenizer test/mamba3/models/mamba3-siso-187m --lora test/mamba3/models/runs/mamba3-siso-187m-gated/lora.bin --detect-only

# Run a base model without its LoRA
./formers-cli --models test/mamba3/models -m test/mamba3/models/mamba3_siso_187m.nimq --config test/mamba3/models/mamba3-siso-187m/config.json --tokenizer test/mamba3/models/mamba3-siso-187m --no-lora -p 'Write a Python function to check if a string is a palindrome' -n 64 --temp 0.7 --backend metal
./formers-cli --models <dir> --detect-only
```

### Chat (like `llama-cli -cnv`)

```bash
./formers-cli --models test/deepseek-inference/models -cnv
./formers-cli --models test/codestral/models -cnv -p "You are a coding assistant"
```

```
> write a fibonacci function
(reply)
> add memoization
(reply, the previous turn is still in context)
```

The model is loaded once and the context is kept between turns. In chat `-p` is the system
prompt and `-n` limits each reply (default 512). End a line with `\` to continue on the next
line; `/exit` or end of input quits. Ctrl+C during a reply stops it, Ctrl+C at the prompt
quits.

- Llama: the KV cache holds `-c` tokens (default 1024) and is resident on the GPU for every
  layer, **allocated once before prefill** like `nim_inference.generate`. It takes about
  2 × layers × kv_heads × ctx × head_dim × 8 bytes (GPU + RAM): about 2 GiB per 1024 tokens
  for DeepSeek 6.7B. On a 16 GB machine whose iGPU shares the RAM, a large `-c` pushes the
  mmapped weights out and tok/s drops sharply. Each turn tokenizes and feeds only the new
  chat-template text (end of the previous reply + the user message + assistant header),
  like llama.cpp's `common_chat_format_single`. Every turn is a prefill: the flash prefill
  attends to the cached turns too (with `BYBY_FLASH_PREFILL=0`, or if it fails once, later
  turns go through `forwardStep` decode instead). A full context is reported and the chat
  stops.
- Mamba-2: the recurrent state lives on the GPU, there is no context limit. Each turn feeds
  `</s>` (when the previous reply was cut short) + `[INST] ...[/INST]`.
- Mamba-3 and FIR graph models (`runtime graph` in `model.fir`): a template-driven loop in
  `models/mamba2` (`fmTemplateChatLoop`). The prompt is the model's chat template (`chat_template`
  in `tokenizer_config.json` or a `chat_template.jinja` next to it); a missing template is an
  error before the weights load. Mamba-3 keeps its recurrent state on the GPU; a graph model
  keeps its KV cache, so the context is `positions` (limited by `-c`). Templates ship in the
  GPT-2 and Mistral-style model folders (`chat_template.jinja`).

Chat templates that do not emit `bos_token` (DeepSeek-coder, TinyLlama) get BOS prepended
when the tokenizer adds one, like llama.cpp.

While generating, tok/s is shown in the **terminal window title**, never in the scrollback
(a line pinned with cursor moves used to overwrite scrolled log lines). `--no-progress`
turns it off.

### Startup

Llama chat: load the weights, resident upload + Q4 autotune, allocate the KV cache, then a
**short warmup** (a 4-token prefill and 2 decode steps create the prefill/decode pipelines,
then the KV cache is reset). `ready: warmup N s (decode ~M ms/tok)` is printed before the
`> ` prompt; `--no-warmup` skips it. A single prompt has no warmup, like `nim_inference`.

Mamba-2 warms up with decode steps until the step time settles. Native resident prefill
consumes every prompt token except the last in batches of `BYBY_UBATCH` rows (default
512; `BYBY_PREFILL_BATCH_SIZE` is the older name). A 247-token prompt therefore runs one
246-row prefill, followed by the final decode step for logits. A tail smaller than
`BYBY_PREFILL_MIN_ROWS` (default 5) uses decode instead. Longer prompts carry state between
batches; `BYBY_UBATCH=0` permits up to 4096 rows per batch.

On a Vulkan dGPU with tensor cores (`prefill=tensor-cores-only` in the device line),
the warmup also runs one representative batch and later chat turns prefill with the
current recurrent state. A new native prompt length may compile new scan kernels;
compile/autotune time is shown separately and excluded from prompt-eval throughput.
With `BYBY_ONE_DISPATCH=1`, later turns decode because their state lives apart from
the resident prefill state.

On Vulkan, `firlift --run` records the native Codestral batch widths and SSD
pipeline with the actual prompt. A new lift writes the graph and config only.
The FIR runner reopens the original `.nimq` and LoRA, merges LoRA on the GPU,
and replays the recorded batches. See [Codestral on Vulkan](https://github.com/byby-corp/nimformers-framework/blob/main/docs/en/fir-script-lift.md#codestral-on-vulkan).

Mamba-3 chat feeds each turn through the prefill scheduler of `test/mamba3`: every token
but the last in chunks of 128, 32 and 8 tokens, the fewer than 8 left over as decode steps,
and the last token as a decode step with logits. Only those chunk lengths exist, so
`ready: warmup N s (prefill chunks of 128/32/8 tok, decode)` compiles all their kernels
before the `> ` prompt, the prompt-eval and eval speeds printed for the turns contain no
kernel setup/JIT, and `--no-warmup` skips it (the first turn then pays the JIT).
`BYBY_CHAT_PREFILL=0` feeds every token as a decode step instead. The scheduler's own
variables (`BYBY_UBATCH`, `BYBY_PREFILL_CB_MS`, `BYBY_PREFILL_LAYERS_PER_CB`) are described
in [`test/mamba3/README.md`](https://github.com/byby-corp/nimformers-framework/blob/main/test/mamba3/README.md).

### Logs

Quiet by default: the loader, LoRA, JIT, Metal and kernel-tuning logs of the libraries
(which write to fd 1/2 directly) go to `/dev/null`, and only formers.n's own lines show:
one `loading` line, `ready`, the generated text, the statistics and errors. `-v/--verbose`
shows everything, as before. An error in quiet mode prints its message and suggests
`--verbose` for the full log. Use `--verbose` to see Mamba-3 runtime statistics; set
`BYBY_METAL_JIT_LOG=0` to suppress Metal JIT messages in verbose output.

A Mamba-2 LoRA is merged into the resident FP4-KM weights at startup by
`infer_lora.mergeResidentLoraIfEnabled`. Decode uses those merged weights directly. A
failed or partial merge stops the run. With `BYBY_CODESTRAL_TOKEN_IDS=1`, both
native and FIR print the generated IDs in a `[codestral-tokens]` line.

Flags: `--models`, `-m/--model`, `--lora`, `--no-lora`, `--config`, `--tokenizer`,
`-p/--prompt`, `-f/--file`, `--system`, `--raw-prompt`, `-n/--n-predict`, `--temp`,
`--top-p`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, `-s/--seed`, `--backend`,
`-ngl/--ngl/--n-gpu-layers`, `-cnv/--conversation`, `-i/--interactive`, `-c/--ctx-size`,
`--no-progress`, `--no-warmup`, `-v/--verbose`, `--detect-only`, `--fir`, `--prompt-ids`,
`--fir-f32`, `--fir-check`, `-h`. Exit codes: 0 ok, 1 runtime error,
2 bad options, 3 unsupported model.

## Module API

Every module is BybyLang (`src/formers/**.bybylang`); `formers_cli.bybylang` only parses the
options and calls `fmRun`.

| Module | Functions |
| --- | --- |
| `cli/options` | `fmDefaultOptions`, `fmParseOptions` (argv → options, exit code 2 on a bad flag), `fmUsage`, `fmOptValue`, `fmToInt`, `fmToFloat` |
| `io/model_files` | `fmFindModelFiles` (weights, LoRA, config and tokenizer from `--models`), `fmSearchDirs`, `fmPickNimq`, `fmFilesWithExt`, `fmHasTokenizer` |
| `io/headers` | `fmReadNimqHeader`, `fmReadLoraHeader`, `fmIsLoraBin`, `fmLayerCount`, `fmShapeIndex`, `fmReadI32`, `fmReadStr`, `fmSkip` (headers only, no tensor data) |
| `arch/detect` | `fmParseConfig`, `fmModelType`, `fmLooksLlama`, `fmLooksMamba2`, `fmExpectShape`, `fmCheckHfTokenizer`, `fmJInt`, `fmJFloat`, `fmJRequired` |
| `router` | `fmRun`: detection → `fmRunLlama` or `fmRunMamba2`, exit code 3 for an unsupported model |
| `models/llama` | `fmRunLlama`, `fmLlamaLoad`, `fmLlamaNewChat`, `fmLlamaReset`, `fmLlamaFeed` (flash prefill of a turn, decode if it fails), `fmLlamaWarmup`, `fmLlamaReplyTo`, `fmLlamaChatLoop`, `fmLlamaPromptIds`, `fmLlamaWithBos`, `fmLlamaKvMiB`, `fmLlamaStats`, `fmCommonPrefix` |
| `models/mamba2` | `fmRunMamba2`, `fmMambaLoadBase`, `fmMambaLoadLora`, `fmMambaPrepareGpu`, `fmMambaNewChat`, `fmMambaFeed`, `fmMambaPrefillChunk`, `fmMambaPrefillPieces`, `fmMambaResidentPrefill`, `fmMambaTensorCores`, `fmMambaWarmup`, `fmMambaReplyTo`, `fmMambaGenerate`, `fmMambaChatLoop`, `fmMambaTurnText`, `fmMambaSetNorm`, `fmMambaStats` |
| `sampling/sampler` | `fmNewSampler` (temp, top-p, min-p, repeat penalty, seed), `fmSample`, `fmSamplerSummary` |
| `runtime/console` | `fmConsoleInit` (quiet mode: library fd 1/2 → `/dev/null`), `fmSay`, `fmOut`, `fmErr`, `fmQuiet`, `fmReadTurn` (multi-line `\` input), `fmLibStdout`, `fmOutIsTty`, `fmErrIsTty` |
| `runtime/signals` | `fmOnCtrlC`, `fmStopRequested`, `fmClearStop`, `fmSetGenerating`, `fmShowProgress` / `fmEndProgress` (tok/s in the window title), `fmLiveProgress` |

Environment variables the Llama route reads through `nim_inference`:
`BYBY_FLASH_PREFILL` (default 1; 0 keeps the old prefill), `BYBY_PREFILL_CB_MS` (GPU time per
prefill command buffer, default 300), `BYBY_DECODE_CB_MS` (a decode token is split only when it
takes longer, default 1500), `BYBY_PREFILL_MAX_ROWS` (default 512), `BYBY_PREFILL_SESSION_MB`
(default 1024). Command buffers are only split where `sessionPacesCommandBuffers` is true, never
on Apple Silicon.

## Not done yet

- `--ngl` accepts only values ≥ the layer count (default: all). `nim_inference`'s decode
  refuses non-resident layers and Mamba-2 encodes a whole token in one command buffer, so a
  partial offload is reported as an error instead of being ignored.
- Llama single prompt: `--min-p`, `--repeat-penalty` and `--repeat-last-n` have no effect
  because `nim_inference.generate` takes only temp/top-p; they apply in `-cnv`. Mistral's
  sliding window is not emulated. `head_dim` ≠ hidden/heads, attention bias and
  rope_scaling other than linear/dynamic are rejected.
- Llama chat: no `/reset` or context shifting when full.
- Mamba-2 sizes come from the config. Kernel defaults come from
  `infer_lora.configureInferenceDefaults`. End-to-end Codestral 7B results are
  recorded in the [Codestral benchmark](https://github.com/byby-corp/nimformers-framework/blob/main/test/codestral/benchmark.md).

## Graph models through FIR

A directory whose `model.fir` declares `runtime graph` runs directly from its
`model.safetensors` with `tokenizer.json` (native HF BPE); no `.nimq` conversion and
no model-specific code in formers.n. `models/gpt2-125m` is a complete example.

```sh
make
./formers-cli --fir-check models/gpt2-125m/model.fir
./formers-cli --models models/gpt2-125m \
  --fir models/gpt2-125m/model.fir --raw -p "Hello, my name is" -n 32 --temp 0 --backend cpu
# GPU check outside the sandbox (or use --backend vulkan)
./formers-cli --models models/gpt2-125m \
  --fir models/gpt2-125m/model.fir --raw -p "Hello, my name is" -n 32 --temp 0 --backend metal
make fir-test
python3 models/gpt2-125m/check_hf.py --backend cpu
```

`src/formers/ir/fir_graph.bybylang` schedules the whole FIR decode graph in one GPU
session per token; `fir_kernel.bybylang` turns the `kernel ... endkernel` blocks of
`model.fir` into `VmProgram`s (one `session_vm.emit*` call per line), so the model's own
operations (layernorm, `gelu_new`, bias add, cached attention) live in the model
file, not in Nim. `models/fir_model.bybylang` handles tokenization, the shared sampler, EOS
and generation (chat lives in `models/mamba2.bybylang`); `io/safetensors.bybylang` loads only graph weights.
Linear layers are Q4 resident by default (`--fir-f32` keeps them fp32 as the
correctness reference). Tests run the file's kernels via `runGrid` and full tiny graphs
through the production CPU backend (tolerance `1e-4`), and reject malformed kernel blocks.

For a Vulkan dGPU that exposes `VK_KHR_cooperative_matrix`, lift Q4 prefill GEMMs
as custom Tensor Core micro-kernels with `FIRLIFT_Q4_GEMM=tensor_core`. The FIR
node's Vulkan JIT emits `coopMatMulAdd` directly; it remains on the FIR micro
dispatch path. The mode requires `K` divisible by 64 and even Q4 groups.
The runtime picks its row tile (16, 32 or 64) per dispatch from the GPU's SM/CU
count; `BYBY_FIR_Q4_COOP_ROWS` fixes it and `BYBY_FIR_Q4_COOP_WG_PER_UNIT` sets the
workgroups each SM/CU should get.

Q4 decode GEMVs on Vulkan lift by default (`FIRLIFT_Q4_GEMV=subgroup`) to a custom
micro-kernel with the native decode algorithm: coalesced `uvec4` weight loads, the
group scale/zero applied once per load unit, and a `subgroupAdd` sum on GPUs whose
compute subgroups are 32 wide (NVIDIA), a shared-memory sum elsewhere. It needs `K`
and the Q4 group size divisible by 8. `BYBY_FIR_Q4_GEMV_ROWS` (1, 2, 4; default 2)
sets the output rows per subgroup and `BYBY_FIR_Q4_GEMV_REDUCE` (auto, subgroup,
shared) the sum; `BYBY_FIR_Q4_COOP_VERBOSE=1` prints the choices once per kernel.
After updating the repository and submodules, `make` rebuilds both
tools. The AOT CLI contains its own VM opcode validator and JIT, and the build
checks a tiny Tensor Core FIR fixture before installing the CLI. Run the lifted
graph with `BYBY_FIR_Q4_BACKEND=micro`.

Without `--fir`, the model directory's `model.fir` is used. This is one-shot
completion (`-cnv` chat uses the model's chat template); partial offload, unsupported config variants and context overflow
are rejected. On Intel Iris Plus 640, chat decode runs at 8.57 tok/s (Metal) and 11.40 tok/s (Vulkan) with Q4,
10.78 / 8.54 tok/s with `--fir-f32`; see
[`models/gpt2-125m/benchmark.md`](https://github.com/byby-corp/nimformers-framework/blob/main/models/gpt2-125m/benchmark.md). The fp32 path matches offline Hugging Face on all 32 greedy
tokens.
