# FIR 1: tài liệu viết model bằng tay

FIR (Formers Intermediate Representation) là định dạng text mô tả một graph inference. File FIR có thể chạy trực tiếp bằng `formers-cli --fir`; người viết model có thể tự khai báo buffer, weight, kernel VM và các node.

Tài liệu này mô tả contract của runner hiện tại. Để tạo FIR từ Python thay vì viết text thủ công, xem [`fir-script.md`](fir-script.md).

## 1. Chạy và kiểm tra

```sh
make
./formers-cli --fir-check model.fir
./formers-cli --models models/my-model \
  --fir model.fir --raw -p "Hello" -n 32 --temp 0 --backend cpu
```

Một model graph cần hai file liền kề:

- `model.fir`: graph và kernel.
- `config.json`: kích thước model, epsilon và các giá trị symbol.

`config` trong FIR có thể trỏ tới file config khác.

```text
fir 1
model tiny
config config.json
runtime graph
layout script
```

Các dòng khai báo được ngăn cách bởi newline. Nội dung sau `#` đến hết dòng là comment. Phần tử trong kernel cũng là dòng mnemonic; code bên trong kernel không dùng comment.

## 2. Header

| Khai báo | Ý nghĩa |
|---|---|
| `fir 1` | Bắt buộc, chọn FIR format version 1 |
| `model NAME` | Tên graph, `NAME` là identifier |
| `config PATH` | Đường dẫn config tương đối với file FIR |
| `runtime graph` | Bắt buộc để runner resident graph thực thi file |
| `layout classic|script` | `script` dành cho graph tự script; `classic` dành cho graph native/framework |
| `script_abi 1|2` | Chỉ dùng với `layout script`; ABI 2 thêm resident Q4 |
| `prefix A B` | Khi load tensor, thử tên plain rồi lần lượt các prefix |
| `epsilon KEY` | Đọc epsilon normalization từ config key |

Mặc định layout là `classic`.

## 3. Symbol và config

Tất cả positive integer trong `config.json` được nạp thành symbol. FIR cũng hỗ trợ alias bằng biểu thức integer:

```text
sym hidden = d_model
sym inter = d_model * 4
sym head_dim = hidden / n_head
```

Biểu thức chỉ hỗ trợ `+`, `-`, `*`, `/` và dấu ngoặc. Dấu `/` là integer division.

Kiểm tra config hoặc symbol:

```text
require config model_type llama
require config vocab_size 32000
require sym vocab_size = vocab
require sym inter = hidden * 4
require feature resident_q4
```

`require config` chỉ bắt buộc nếu config key có mặt. `require sym` bắt buộc biểu thức hai vế bằng nhau.

Feature script hiện được whitelist:

- `weights_bf16`
- `weights_f16`
- `resident_q4`
- `codestral_resident`

Resident Q4 cần `script_abi 2`, feature `resident_q4`, và weight dtype `q4r...`.

## 4. Buffer

Activation buffer:

```text
buf tokens f32 1 input:token
buf position f32 1 input:position
buf logits f32 vocab output:logits
buf hidden f32 hidden per_layer
```

```text
buf NAME f32 COUNT [per_layer] [input:ROLE|output:ROLE]
```

- Buffer runtime dùng dtype `f32`.
- `COUNT` có thể là symbol hoặc integer expression.
- `per_layer` tạo một bản buffer riêng cho từng layer trong `repeat layers`.
- Role hợp lệ hiện được runner dùng: `input:token`, `input:position`, `output:logits`.
- Một graph graph exports một logits output; batch > 1 chưa thuộc ABI decode.

Weight matrix:

```text
weight wte_weight f32 wte.weight tensor [vocab,hidden]
weight fc_weight q4 fc.weight tensor [hidden,inter]
```

```text
weight NAME DTYPE CHECKPOINT_NAME tensor [DIM1,DIM2,...]
```

Weight dtype hỗ trợ:

| Dtype | Ý nghĩa |
|---|---|
| `f32` | Weight float32 trong safetensors/checkpoint |
| `q4` | Dạng resident `[in,out]` được quantize lúc load |
| `q4t` | Script resident `[out,in]` |
| `q4bN` | Weight Q4 đóng gói trong arena; `N` là group size, mặc định 32 |
| `q4rN` | Weight resident Q4; cần ABI 2 |
| `f32a` | Matrix resident trong arena |
| `fp4km` | Packed FP4 kernel weight |
| `raw` | Byte/word weight được slot kernel đọc trực tiếp |

Tên checkpoint phải khớp weight trong safetensors hoặc `.fir_flat` export. `prefix` là fallback tên tensor.

## 5. Constant và view

Tạo một constant từ file/upload sidecar:

```text
init NAME checkpoint OFFSET BYTE_COUNT
init NAME trace.data OFFSET BYTE_COUNT
```

Các initializer native Codestral dùng:

```text
initzero NAME
initnative NAME SOURCE_NAME
initwords NAME 00000000 3f800000
```

View là một lát của activation:

```text
view q_view hidden 0 head_dim
```

```text
view NAME BASE OFFSET COUNT [input:ROLE|output:ROLE]
```

Offset và count tính bằng float words, bắt đầu tại 0, và lát phải nằm trong base buffer.

## 6. Repeat

Một homogeneous layer stack có thể chạy qua vòng repeat:

```text
repeat layers
node norm1 builtin rms_norm hidden norm1_weight -> hidden_norm
node attn micro script.attention in0 q k v -> attn_out
endrepeat
```

Mỗi buffer `per_layer` có một instance cho mỗi layer. Weight được phân giải bằng tên tensor checkpoint đã khai báo; tên có thể chứa `{i}` để chọn tensor có chỉ số layer. Mỗi node bên trong repeat được thực thi cho từng layer.

FIR hỗ trợ một repeat stack duy nhất. Heterogeneous stacks nên unroll hoặc tách thành nhiều graph.

## 7. Kernel VM

Khai báo kernel:

```text
kernel script.copy in=1 out=1 threads=out0.size tg=1 tgbytes=16
  rtou 0 0
  uloadf32 1 0 @in0
  ustoref32 1 0 @out0
endkernel
```

Tùy chọn:

| Tùy chọn | Ý nghĩa |
|---|---|
| `in=N` | Số activation/weight input port |
| `out=N` | Số output port |
| `threads=EXPR` | Số worker; float expression có thể dùng symbol, port size và `@port(offset)` |
| `tg=N` | Thread-group size |
| `tgbytes=N` | Shared-memory bytes cho thread group |
| `tag=ID` | Metadata op identity, chỉ `layout script` |
| `size=a,b,c` | Shape equations phục vụ slot kernel |
| `expect=a,b,c` | Shape checks |
| `layout=slots` | Kernel nhận slot layout thay vì buffer binding thường |
| `slots=a,b,c` | Danh sách slot |
| `rows=B:T` | Thread theo hàng: mỗi B hàng dùng T thread |

`R0` là thread id của worker. Float register kết quả được round f32 sau mỗi instruction. Một VM dispatch bị giới hạn `2^24` bước.

### Mnemonics Python VM hỗ trợ

| Mnemonic | Arguments | Ý nghĩa |
|---|---|---|
| `nop`, `forend`, `ifend` | 0 | Không làm gì / đóng loop hoặc branch |
| `forbegin R` | 1 | Lặp theo count trong register |
| `ifbegin R` | 1 | Branch theo register |
| `add/sub/mul/div Rr Rb Rc` | 3 | Float arithmetic |
| `fma Ra Rb Rc Rd` | 4 | `Ra = Rb * Rc + Rd` |
| `cmplt Ra Rb Rc` | 3 | So sánh float |
| `uadd/umul Ra Rb Rc` | 3 | Integer arithmetic 32-bit |
| `exp/neg/sigmoid/softplus/rsqrt/rtou/utor` | 2 | Float unary operation |
| `uconst Ru K` | 2 | Integer constant |
| `uaddk/umulk/uandk/ushrk/ushlk Ru Rb K` | 3 | Integer operation với constant |
| `uloadf32 Ru Raddr K` | 3 | Load float theo địa chỉ |
| `ustoref32 Rvalue Raddr K` | 3 | Store float theo địa chỉ |
| `addconst/mulconst Ru Rb F` | 3 | Float cộng/nhân với constant |
| `loadconstf32 R F` | 2 | Load float constant |

Bảng native cũng hỗ trợ thêm thread-group/atomic mnemonics. Khi dùng mnemonics không có trong bảng Python VM, dùng native runner để validate và kiểm tra bằng `firlift`.

## 8. Node

```text
node NAME KIND OP inputs -> outputs
```

Các node kind:

| Kind | Ý nghĩa |
|---|---|
| `micro` | Build kernel bằng tên trong `kernel` hoặc framework registry |
| `ext` | Gọi external kernel cài đặt sẵn |
| `builtin` | Gọi builtin framework kernel |
| `session` | Gọi native session/VM operation; chủ yếu dùng graph lifted/native |

Mỗi input và output đều phải là buffer đã khai báo. Micro node chỉ ra đúng số input/output đã khai báo trong `kernel`.

### External resident

| Op | Inputs | Outputs | Shape |
|---|---|---|---|
| `fir.embedding` | `[N] index`, weight `[vocab,width]` | `[N,width]` | Chỉ role token/position và graph ABI |
| `fir.linear` | `x`, weight `[in,out]` | `x[...,out]` | Dùng cho `[in,out]`; hỗ trợ f32 và q4 |
| `fir.linear_t` | `x`, weight `[out,in]` | `x[...,out]` | Dùng cho lm_head/transpose; weight thường f32 |

External classic/Mamba registry bổ sung:

- `m3.gemv_q4`
- `m3.embedding`
- `m3.prepare`
- `m3.ssm_step`
- `m3.carry`
- `m3.silu_mul`

Các op classic thường yêu cầu tên buffer và kích thước khớp framework memory ABI.

## 9. Multi-row phase

Script graph có thể khai báo prefill/decode phase:

```text
phase prefill rows=512 logits=prefill_logits
phase decode
```

- `phase NAME rows=N` chạy một prefill block tối đa N hàng.
- `logits=BUFFER` chứa `rows*vocab` giá trị logits.
- `last=BUFFER` chứa logits cuối cùng của block.
- `partial` cho phép chạy ít hàng hơn declared.
- `phase decode` đánh dấu node chạy một token decode.

Các node sau `phase prefill` thuộc phase đó đến declaration `phase` kế tiếp.

## 10. Validation

Runner kiểm tra:

- FIR version, model name, runtime và layout.
- Config/symbol requirement.
- Duplicate buffer/kernel/node.
- Buffer role, weight dtype và shape.
- Kernel declaration, option và range.
- Node kind, op, input/output arity.
- Repeat scope được đóng và mỗi graph có một stack.
- Resident external shape.

Nếu fail, fix theo message từ `--fir-check` thay vì chỉ kiểm tra output inference.

## 11. Ví dụ graph tối thiểu

```text
fir 1
model copy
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
buf hidden f32 hidden
buf logits f32 vocab output:logits

node lookup ext fir.embedding token embed_weight -> hidden
node head ext fir.linear hidden head_weight -> logits
```

Ví dụ này yêu cầu `config.json` có `vocab_size`; embedding weight có shape
`[vocab,hidden]`, head weight có shape `[hidden,vocab]`. `fir.embedding` và
`fir.linear` đều có arity 2 → 1.
