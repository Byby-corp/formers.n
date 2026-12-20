# Tài liệu formers.n

`formers.n` là framework suy luận mô hình dùng BybyLang/Nim và nimformers. Chương
trình `formers-cli` tự nhận diện model từ thư mục được truyền qua `--models`, hỗ
trợ các nhánh Llama, Mamba-2/Codestral, Mamba-3 SISO và graph FIR tự định nghĩa.

## Cài đặt và build

Cần Nimble và package `nimformers`:

```sh
nimble install https://github.com/byby-corp/formers.n@#head
formers-cli --models <thu-muc-model> --detect-only
```

Từ source:

```sh
git clone https://github.com/byby-corp/formers.n
cd formers.n
nimble install
# Hoặc build tại chỗ khi nimformers đã cài:
make
make test
make fir-test
```

`make` cần `nimformers` qua `nimble path nimformers`; đặt `NIMFORMERS_DIR` để
trỏ tới checkout khác có cùng cấu trúc. `FORMERS_MODELS_ROOT` chọn thư mục gốc
cho các test dùng model đã tải.

Binary phát hành có cho Linux x86-64, macOS Intel và Apple Silicon, kèm
`formers-cli`, `firlift` và checksum SHA-256. Có thể chạy container:

```sh
docker run --rm --entrypoint formers-cli ghcr.io/byby-corp/formers.n:0.1.0 --help
docker run --rm --entrypoint firlift ghcr.io/byby-corp/formers.n:0.1.0 --help
```

Khi phát hành phiên bản mới, đồng bộ trường `version` trong `formers_n.nimble`
với `run-name` trong `.github/workflows/release.yml`.

## CLI

```sh
formers-cli --models <dir> --prompt "Xin chào" --n-predict 64
formers-cli --models <dir> --detect-only
formers-cli --models <dir> --conversation
```

Các nhóm tùy chọn chính:

| Nhóm | Cờ |
|---|---|
| Chọn model | `--models`, `-m/--model`, `--config`, `--tokenizer`, `--lora`, `--no-lora` |
| Prompt và chat | `-p/--prompt`, `-f/--file`, `--system`, `--raw-prompt`, `-cnv/--conversation`, `-i/--interactive` |
| Sinh token | `-n/--n-predict`, `--temp`, `--top-p`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, `-s/--seed` |
| Runtime | `--backend`, `-c/--ctx-size`, `-ngl/--ngl`, `--no-progress`, `--no-warmup`, `-v/--verbose` |
| FIR | `--fir`, `--fir-check`, `--fir-f32`, `--prompt-ids` |

Exit code: `0` thành công, `1` lỗi runtime, `2` tham số không hợp lệ, `3`
không hỗ trợ model. Dùng `--detect-only` để kiểm tra cấu hình và shape tensor mà
không nạp weight hay chạy inference.

Model được nhận diện khi metadata, số layer, kích thước hidden/head/FFN/vocab,
shape tensor và pattern LoRA khớp với kiến trúc được hỗ trợ. Sai khác bị từ
chối kèm nguyên nhân; model ngoài các route được liệt kê trả trạng thái unknown.

| Dấu hiệu model | Route |
|---|---|
| Llama/Mistral `.nimq` với tensor projection tương ứng | Llama runner của nimformers |
| Mamba-2 `.nimq` | Mamba-2; có thể kèm LoRA thường hoặc Linear++ |
| Codestral `.nimq` và LoRA | Mamba-2/Codestral runner |
| Mamba-3 SISO, cấu hình 187M hoặc 1.5B | Mamba-3 resident runner |
| safetensors F32 cùng `model.fir` có `runtime graph` | FIR graph runner |
| Các kiến trúc/shape khác | `unknown`, exit code 3 |

Model Llama cần tokenizer Hugging Face hợp lệ. Model FIR tiêu chuẩn dùng
`model.safetensors` và `tokenizer.json`; graph Codestral resident là trường hợp
riêng cần checkpoint gốc và backend Vulkan.

## Chat và runtime

- Model chỉ được load một lần; mỗi lượt chat tiếp tục từ context/recurrent state.
- `-p` trong chế độ chat là system prompt; `-n` giới hạn token mỗi câu trả lời.
- Kết thúc dòng bằng `\` để nối nhiều dòng; `/exit` hoặc EOF để thoát.
- Ctrl+C khi đang sinh sẽ dừng lượt hiện tại; tại prompt sẽ thoát.
- Tốc độ token hiển thị trên tiêu đề terminal; `--no-progress` tắt.
- Log thư viện được ẩn mặc định; `--verbose` bật log đầy đủ.
- Llama sử dụng KV cache giới hạn bởi context. Mamba-2/Mamba-3 giữ recurrent state;
  Mamba-3 và graph FIR dùng chat template trong thư mục tokenizer khi có.
- Mamba LoRA được nạp/merge theo runtime model. Lỗi merge làm dừng chạy, không
  tiếp tục trong trạng thái một phần.
- Llama KV cache được cấp phát trước prefill; bộ nhớ xấp xỉ
  `2 * layers * kv_heads * context * head_dim * 8` bytes cho cấu hình hiện
  dùng. Giảm `-c/--ctx-size` nếu iGPU chia sẻ RAM bị thiếu bộ nhớ.
- Mamba-2 prefill chạy theo batch. `BYBY_UBATCH` mặc định 512; tail nhỏ hơn
  `BYBY_PREFILL_MIN_ROWS` mặc định 5 sẽ dùng decode. `BYBY_ONE_DISPATCH=1`
  ép các lượt Codestral tiếp theo về decode.
- Mamba-3 chat prefill chia chunk theo scheduler 128/32/8 token; đặt
  `BYBY_CHAT_PREFILL=0` để dùng decode cho mọi token.
- Llama prefill variables: `BYBY_FLASH_PREFILL` (mặc định 1),
  `BYBY_PREFILL_CB_MS` (300 ms), `BYBY_DECODE_CB_MS` (1500 ms),
  `BYBY_PREFILL_MAX_ROWS` (512), `BYBY_PREFILL_SESSION_MB` (1024).
- `--no-warmup` bỏ compile/autotune warmup; lần chạy đầu có thể chậm hơn.
- `-v/--verbose` bật log thư viện; `BYBY_METAL_JIT_LOG=0` tắt Metal JIT log.

Các tùy chọn `--min-p`, `--repeat-penalty` và `--repeat-last-n` áp dụng trong
chat Llama; chế độ one-shot Llama hiện không dùng hết các tùy chọn này.
Llama chat dừng khi KV context đầy, chưa có context shifting hoặc `/reset`.
Sliding-window Mistral và partial GPU offload chưa được giả lập đầy đủ.

Ví dụ Mamba-3 với LoRA:

```sh
formers-cli --models models \
  -m models/mamba3_siso_187m.nimq \
  --config models/mamba3-siso-187m/config.json \
  --tokenizer models/mamba3-siso-187m \
  --lora models/runs/mamba3-siso-187m-gated/lora.bin \
  -p "Write a Python function" -n 64 --backend metal
```

Chi tiết lịch prefill, warmup và biến môi trường hiệu năng phụ thuộc backend; xem
bản [README tiếng Anh](../../README.md) và benchmark tương ứng.

## Python API

Package `python/formers` chỉ dùng standard library:

```sh
make
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
```

```python
from formers import Model

model = Model("path/to/models", backend="auto")
text = model.generate("Giải thích hash table", max_tokens=128)
with model.chat() as chat:
    reply = chat.send("Xin chào")
```

`cli_path=` hoặc `FORMERS_CLI` chọn executable. Các keyword option được chuyển
thành cờ CLI; `env={...}` đặt environment cho subprocess, giá trị `None` xóa
biến kế thừa.

- `Model.detect()` trả báo cáo nhận diện.
- `Model.generate(..., stream=True)` yield từng dòng stdout.
- `Model.generate_ids(prompt_ids, ...)` trả danh sách token id.
- `Model.generate_batch(...)` và `Model.generate_ids_batch(...)` chạy các
  batch đã được cấu hình.
- `Model.chat()` là context manager cho nhiều lượt.
- `formers.check_fir(path, cli_path=None, fir_f32=False)` chạy kiểm tra FIR.
- `Model.lift_fir(...)` ghi trace native và tạo model FIR bằng `firlift`.
- `python -m formers.server --models <dir>` mở server tương thích OpenAI tại
  `/v1/models` và `/v1/chat/completions`.

Chạy test wrapper:

```sh
cd python
python3 -m unittest tests.test_formers
```

## FIR

FIR là graph inference dạng text. `--fir-check` phân tích file, resolve registry
và build kernel mà không nạp weight. `--fir <file.fir>` chạy graph; graph mô tả
toàn bộ phép tính, weight lấy từ checkpoint bên ngoài.

- [Ngôn ngữ FIR 1 và contract runner](fir.md)
- [API Python formers.fir đầy đủ](fir-script.md)
- [Bảng hỗ trợ API PyTorch/FIR](fir-script-coverage.md)
- [Danh sách overload ATen](fir-script-aten-coverage.md)

`make fir-test` kiểm tra parser, registry, reference và graph nhỏ trên CPU.
`make firlift` build lifter; `firlift --run COMMAND...` trace một lần chạy native
và chuyển graph/dispatch thành FIR. Dữ liệu lift Codestral phụ thuộc checkpoint
gốc, LoRA và backend Vulkan; xem phần tương ứng trong README tiếng Anh.

## Kiến trúc source

| Đường dẫn | Vai trò |
|---|---|
| `src/formers_cli.bybylang` | Entry point, parse option và route model |
| `src/formers/cli` | Option, default, usage |
| `src/formers/io` | Tìm model, đọc header `.nimq`/LoRA |
| `src/formers/arch` | Phân tích config và xác thực shape |
| `src/formers/models` | Runner Llama, Mamba-2, Mamba-3 và graph FIR |
| `src/formers/ir` | FIR parser, type, kernel registry và scheduler |
| `src/formers/sampling` | Sampler temperature/top-p/min-p/repeat penalty |
| `src/formers/runtime` | Console, signal và progress |
| `python/formers` | Python wrapper, server và FIR front end |
| `firlift` | Recorder, parser và lifter trace sang FIR |
| `tests`, `python/tests`, `conformance` | Test runner, Python frontend và coverage |

## Module API BybyLang

Các module được import theo đường dẫn `src/formers/**/*.bybylang`.

| Module | API tiêu biểu |
|---|---|
| `cli/options` | `fmDefaultOptions`, `fmParseOptions`, `fmUsage`, `fmOptValue`, `fmToInt`, `fmToFloat` |
| `io/model_files` | `fmFindModelFiles`, `fmSearchDirs`, `fmPickNimq`, `fmFilesWithExt`, `fmHasTokenizer` |
| `io/headers` | Header `.nimq`/LoRA: `fmReadNimqHeader`, `fmReadLoraHeader`, shape/string/int readers |
| `arch/detect` | `fmParseConfig`, `fmModelType`, architecture predicates, tensor-shape checks |
| `router` | `fmRun`: detect rồi gọi runner tương ứng |
| `models/llama` | Load, chat state, feed, warmup, reply, prompt IDs, stats |
| `models/mamba2` | Base/LoRA load, GPU setup, prefill/decode, chat, generation, stats |
| `models/mamba3` | Mamba-3 SISO runner và chat/generation |
| `sampling/sampler` | `fmNewSampler`, `fmSample`, `fmSamplerSummary` |
| `runtime/console` | Quiet/verbose output, prompt input, fd redirection |
| `runtime/signals` | Ctrl+C, stop state, progress và token/sec |
| `ir` | FIR parsing, validation, registry, VM/kernel build và graph scheduler |

## Tài liệu song ngữ

- English: [project overview](../en/README.md), [FIR format](../en/fir.md),
  [Python FIR API](../en/fir-script.md).
- Tiếng Việt: [FIR format](fir.md), [Python FIR API](fir-script.md).

Coverage matrix và ATen inventory được sinh từ mã nguồn. Bản bảng chi tiết tiếng
Anh là dữ liệu tham chiếu chuẩn; trang tiếng Việt giải thích trạng thái và liên
kết đến các bảng đầy đủ.
