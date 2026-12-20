# formers.n documentation

The project overview, installation instructions, CLI usage, runtime behavior and
module summary are maintained in the root [README](../../README.md).

Language switch: [Tiếng Việt](../vi/README.md).

## FIR

- [FIR 1 text format and runner contract](fir.md)
- [Python FIR tracing and export API](fir-script.md)
- [Python / PyTorch inference coverage matrix](fir-script-coverage.md)
- [Complete ATen overload inventory](fir-script-aten-coverage.md)

The coverage matrix and ATen inventory are generated reference material. Regenerate
them from `python/formers/fir/coverage_table.py` and
`conformance/tools/gen_aten_table.py`, respectively.
