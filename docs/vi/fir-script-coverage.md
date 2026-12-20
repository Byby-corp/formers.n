# Ma trận hỗ trợ FIR/PyTorch

Tài liệu này tóm tắt phạm vi `formers.fir` dùng để trace model inference và liên
kết tới [bảng hỗ trợ chi tiết tiếng Anh](../en/fir-script-coverage.md). Bảng
đầy đủ được sinh từ `python/formers/fir/coverage_table.py`; tên op, API và lý do
giới hạn giữ nguyên trong bản tiếng Anh để thống nhất với nguồn dữ liệu.

## Trạng thái

| Nhãn | Ý nghĩa |
|---|---|
| `supported` | API có lowering FIR riêng hoặc được hỗ trợ trực tiếp. |
| `pattern` | Subgraph được nhận diện và fuse thành kernel chuyên biệt. |
| `generic` | Có thể diễn đạt bằng composition các primitive đã hỗ trợ. |
| `unsupported` | Chưa có đường trace/export đúng; blocker được ghi ở bảng chi tiết. |

`from_torch`: `yes` nghĩa là adapter FX nhận target; `no` nghĩa là không nhận;
`unsafe` nghĩa là nhận nhưng ngữ nghĩa không đảm bảo; `n/a` không áp dụng.

## Tổng quan hiện tại

| Trạng thái | Số bề mặt |
|---|---:|
| `supported` | 185 |
| `pattern` | 20 |
| `generic` | 248 |
| `unsupported` | 106 |
| **Tổng** | **559** |

Bảng được sinh tự động. Khi thay đổi API hoặc lowering, cập nhật `coverage_table.py`
rồi chạy:

```sh
PYTHONPATH=python python3 -m formers.fir.coverage_table docs/en/fir-script-coverage.md
```

## Giới hạn chính

- FIR decode ABI hiện nhận một token và một vị trí mỗi bước, batch 1, một logits output.
- Shape được specialize tại trace time; chưa có dynamic sequence/batch dimension.
- Python control flow phải tĩnh; branch phụ thuộc tensor runtime dùng `where`.
- Vòng lặp Python được unroll; `fir.scan` là static unroll, không phải runtime loop node.
- Không có autograd, training graph, in-graph RNG hoặc sampling top-k.
- Cache động, sliding-window ring buffer, cross-attention input và multimodal pixel
  input chưa có runner ABI tổng quát.
- Trạng thái này mô tả implementation; không đồng nghĩa mọi tổ hợp model đã được
  kiểm thử số học hoặc tương thích checkpoint.

## Danh sách ATen

Repo có bảng overload đầy đủ tại
[ATen coverage tiếng Anh](../en/fir-script-aten-coverage.md), được sinh từ
`native_functions.yaml` và đối chiếu với frontend FIR. Đây là bảng inventory,
không phải xác nhận tất cả overload có output số học tương đương.
