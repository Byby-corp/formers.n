# Danh sách hỗ trợ ATen

Bảng chi tiết đầy đủ và danh sách overload PyTorch được duy trì tại
[ATen coverage tiếng Anh](../en/fir-script-aten-coverage.md). Đây là dữ liệu kỹ
thuật sinh từ `native_functions.yaml`, không phải bảo đảm mọi overload cho cùng
base op đều được trace hoặc có ngữ nghĩa tương đương.

## Số liệu trong inventory hiện tại

| Phân loại | Overload |
|---|---:|
| traced | 350 |
| covered by functional variant | 878 |
| ngoài phạm vi inference | 607 |
| còn thiếu | 735 |
| **Tổng** | **2570** |

Core ATen có 100 overload: 76 traced, 7 ngoài phạm vi và 17 còn thiếu.

Nhóm ngoài phạm vi chủ yếu là training/backward, backend-specific, sparse,
optimizer, RNG, complex/FFT và quantized operations. Các mục còn thiếu trong
Core ATen và toàn bộ danh sách theo base name được liệt kê trong bảng tiếng Anh.

Tạo lại bảng khi đổi phiên bản/source PyTorch:

```sh
python3 conformance/tools/gen_aten_table.py \
  --yaml /path/to/pytorch/aten/src/ATen/native/native_functions.yaml \
  --out conformance/aten_ops.json \
  --doc docs/en/fir-script-aten-coverage.md
```
