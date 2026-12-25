"""Trusted child entry point. Install the kernel filter before parsing a submission."""

import ast
import ctypes
import errno
import importlib
import io
import json
import os
import resource
import socket
import sys

# No path opens are allowed once the filter is active, including for lazy imports.
MODULES = (
    "array",
    "bisect",
    "collections",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
)
SYSCALLS = (
    "read write close lseek fstat brk mmap munmap mremap mprotect madvise futex "
    "rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack clock_gettime gettimeofday "
    "getrusage getrandom getpid gettid getuid exit exit_group restart_syscall"
)


def isolate():
    for name in MODULES:
        importlib.import_module(name)
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
    for kind, limit in (
        (resource.RLIMIT_AS, 512 * 1024**2),
        (resource.RLIMIT_FSIZE, 256 * 1024 + 1),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(kind, (limit, limit))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = (ctypes.c_uint,)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    lib.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_uint)
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = (ctypes.c_void_p,)
    context = lib.seccomp_init(0x00050000 | errno.EPERM)
    if not context:
        raise RuntimeError("seccomp initialization failed")
    try:
        for name in SYSCALLS.split():
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0 or lib.seccomp_rule_add(context, 0x7FFF0000, number, 0):
                raise RuntimeError("seccomp allowlist failed")
        if lib.seccomp_load(context):
            raise RuntimeError("seccomp filter installation failed")
    finally:
        lib.seccomp_release(context)
    # Check two real denials before acknowledging readiness or parsing user code.
    for probe in (lambda: os.open(__file__, os.O_RDONLY), socket.socket):
        try:
            probe()
        except PermissionError:
            continue
        raise RuntimeError("Isolation probe failed")


def signature_matches(tree, request):
    name = request["function"]
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        return False
    params = functions[0].args
    names = [item.arg for item in (*params.posonlyargs, *params.args)]
    expected = request["positional_arguments"]
    return (
        not params.vararg
        and not params.kwarg
        and not params.kwonlyargs
        and not params.defaults
        and len(names) == len(request["args"])
        and (expected is None or names == expected)
    )


def main():
    control, ready = map(int, sys.argv[1:])
    with os.fdopen(control, "rb") as source:
        request = json.load(source)
    sys.argv[:] = ["submission.py"]
    isolate()
    os.write(ready, b"isolated")
    os.close(ready)
    try:
        tree = ast.parse(request["code"])
        program = compile(tree, "submission.py", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return 10
    if request["kind"] == "stdio":
        exec(program, {"__name__": "__main__"})
        return 0
    if not signature_matches(tree, request):
        return 11
    scope = {"__name__": "__submission__"}
    sys.stdout = io.StringIO()
    exec(program, scope)
    result = scope[request["function"]](*request["args"])
    try:
        encoded = json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return 12
    os.write(1, (encoded + "\n").encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
