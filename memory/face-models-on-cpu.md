---
name: face-models-on-cpu
description: why the face models run on ONNX Runtime's CPU provider even where there is a GPU, and how a new model is checked on an AMD one
metadata:
  type: project
---

Decided by the user on 2026-11-29: the face models stay on
`CPUExecutionProvider`, run by the scan's worker threads. On AMD, the only
other provider is MIGraphX, and with onnxruntime 1.27.1 from nixpkgs:

- the Python package lacks `libonnxruntime_providers_migraphx.so`;
- with it added, the process aborts once `cv2` is loaded, as protobuf
  registers `tensor_shape.proto` twice;
- it compiles each model for 20-60 s per input shape.

Focus and exposure are computed on the CPU too, as matrix-vector products
of 2^24 rows or more are wrong on ROCm. SigLIP runs on the GPU in
float16, which also keeps clear of ROCm's float32 attention: that returned
garbage on torch 2.13, and raises an error on 2.15 (2026-12-28).

**Why:** a wrong result on ROCm is usually silent.

**How to apply:** compare a new model's output on the GPU with the CPU's
before you trust it, as the slow test
`test_accelerator_agrees_with_cpu` does (`just test -m slow`, which
downloads about 4.8 GB of weights). Try MIGraphX again only with a newer
onnxruntime.
