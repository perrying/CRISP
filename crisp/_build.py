"""Compiles the kernels in csrc/ on first use and loads them with ctypes.

The libraries are kept in ~/.cache/crisp (or $CRISP_CACHE_DIR) under a name that depends on the source, the compiler
command and the machine. Environment: CXX, NVCC (the compilers), NVCC_FLAGS (extra flags). CUDA code is compiled for
the GPUs that torch sees, unless NVCC_FLAGS chooses an architecture.
"""
import ctypes
import functools
import hashlib
import os
import platform
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

_SOURCES = Path(__file__).resolve().parent / 'csrc'


def _command(name: str) -> list:
    if name.endswith('.cpp'):
        native = '-mcpu=native' if platform.machine() in ('arm64', 'aarch64') else '-march=native'
        return shlex.split(os.environ.get('CXX', 'c++')) + ['-O3', '-std=c++17', native, '-shared', '-fPIC', '-pthread']
    path = os.pathsep.join([os.environ.get('PATH', ''), os.path.join(os.environ.get('CUDA_HOME', '/usr/local/cuda'), 'bin')])
    nvcc = shutil.which(os.environ.get('NVCC', 'nvcc'), path=path)
    if nvcc is None:
        raise RuntimeError(f'nvcc, which compiles {name}, was not found: add it to PATH, or set NVCC or CUDA_HOME')
    command = [nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler', '-fPIC']
    if name == 'crisp.cu':   # the labels should not depend on how the compiler contracts floating point operations
        command += ['--fmad=false', '-Xcompiler', '-ffp-contract=off']
    return command + shlex.split(os.environ.get('NVCC_FLAGS', ''))


def _architectures() -> list:
    """nvcc flags for the visible GPUs. By default nvcc compiles for an old architecture, and only drivers that are at
    least as recent as nvcc can translate that code for the GPU."""
    if 'arch' in os.environ.get('NVCC_FLAGS', ''):
        return []
    found = sorted({torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})
    return [flag for major, minor in found for flag in ('-gencode', f'arch=compute_{major}{minor},code=sm_{major}{minor}')]


def _compile(command: list, source: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command + ['-o', str(out), str(source), '-ldl'], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)


@functools.lru_cache(maxsize=None)
def load(name: str) -> ctypes.CDLL:
    """The library compiled from csrc/<name>; raises RuntimeError if it cannot be compiled."""
    source, command = _SOURCES / name, _command(name)
    arch = _architectures() if name.endswith('.cu') else []
    key = hashlib.sha256(source.read_bytes() + repr((command, arch, platform.machine(), platform.node())).encode()).hexdigest()[:16]
    cache = Path(os.environ.get('CRISP_CACHE_DIR', Path.home() / '.cache' / 'crisp'))
    library = cache / f'{name.replace(".", "_")}-{key}.so'
    if not library.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:   # moved into place when complete, for concurrent processes
            out = Path(tmp) / library.name
            result = _compile(command + arch, source, out)
            if result.returncode != 0 and 'nsupported gpu architecture' in result.stdout:   # a GPU newer than nvcc
                result = _compile(command, source, out)
            if result.returncode != 0:
                raise RuntimeError(f'compiling {name} failed:\n{" ".join(command)}\n{result.stdout[-4000:]}')
            os.replace(out, library)
    return ctypes.CDLL(str(library))
