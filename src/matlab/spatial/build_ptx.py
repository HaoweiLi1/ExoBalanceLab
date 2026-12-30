"""Compile the double-precision spatial kernel from a CUDA source file into PTX using NVRTC."""

import ctypes as c
import os
import sys
from pathlib import Path


def main() -> None:
    """Write the same compute_80 program used by the fixed-grid study, with contraction disabled."""
    src, dest = map(Path, sys.argv[1:3])
    nv = c.CDLL(os.environ["EXO_NVRTC"])
    prog = c.c_void_p()
    args = [b"--gpu-architecture=compute_80", b"--fmad=false"]

    def check(code: int) -> None:
        """Report NVRTC diagnostics for a failed compiler call."""
        if code:
            size = c.c_size_t()
            nv.nvrtcGetProgramLogSize(prog, c.byref(size))
            message = c.create_string_buffer(size.value + 1)
            nv.nvrtcGetProgramLog(prog, message)
            raise RuntimeError(code, message.value)

    check(nv.nvrtcCreateProgram(c.byref(prog), src.read_bytes(), b"eno.cu", 0, None, None))
    try:
        check(nv.nvrtcCompileProgram(prog, len(args), (c.c_char_p * len(args))(*args)))
        size = c.c_size_t()
        check(nv.nvrtcGetPTXSize(prog, c.byref(size)))
        ptx = c.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(prog, ptx))
        dest.write_bytes(ptx.value)
    finally:
        check(nv.nvrtcDestroyProgram(c.byref(prog)))


if __name__ == "__main__":
    main()
