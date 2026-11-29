import os

# PyTorch, ONNX Runtime and OpenCV each keep a thread pool. Idle OpenMP threads
# that spin starve the others, so they MUST sleep; it has to be said before
# any of the libraries is loaded.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")
