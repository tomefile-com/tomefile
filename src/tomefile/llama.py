from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from tomefile.errors import tome_error

REPO = "https://github.com/ggml-org/llama.cpp.git"
INSTALL_HINT = "tomefile install-llama"


def cache_bin() -> Path:
    return Path.home() / ".cache" / "tomefile" / "bin"


def source_dir() -> Path:
    return Path.home() / ".cache" / "tomefile" / "src" / "llama.cpp"


def find_llama() -> list[str]:
    server = _first_file(_server_candidates())
    if server is not None:
        return [str(server)]
    app = _first_file(_app_candidates())
    if app is not None:
        return [str(app), "serve"]
    raise missing_llama()


def missing_llama() -> Exception:
    return tome_error(
        "start a model worker",
        "llama.cpp is not installed: neither llama-server nor llama is available",
        "llama-server on PATH, or the llama app with a serve command",
        "tomefile runs GGUF models through llama.cpp. pip install tomefile does not install it. Run: tomefile install-llama",
    )


def doctor() -> tuple[str, int]:
    lines = [
        f"python: {sys.version.split()[0]}",
        f"sqlite-vec: {_sqlite_vec_status()}",
    ]
    try:
        command = find_llama()
    except Exception:
        lines.append("llama.cpp: missing")
        lines.append(f"install: {INSTALL_HINT}")
        lines.append("also: brew install llama.cpp")
        return "\n".join(lines), 1
    lines.append(f"llama.cpp: {' '.join(command)}")
    version = _version(command)
    if not version:
        lines.append("llama.cpp: found but did not run")
        lines.append(f"install: {INSTALL_HINT} --force")
        return "\n".join(lines), 1
    lines.append(f"version: {version}")
    return "\n".join(lines), 0


def install_llama(*, cuda: bool = False, force: bool = False) -> Path:
    if not force:
        try:
            command = find_llama()
        except Exception:
            command = []
        if command and _version(command):
            print(f"already installed: {' '.join(command)}", file=sys.stderr)
            return Path(command[0])
    _require_build_tools()
    if cuda:
        _require_cuda_toolkit()
    source = source_dir()
    _fetch_source(source)
    build = source / "build"
    cmake = ["cmake", "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"]
    if cuda:
        cmake.append("-DGGML_CUDA=ON")
    _run(cmake, cwd=source, task="configure llama.cpp")
    jobs = str(os.cpu_count() or 2)
    _run(
        ["cmake", "--build", str(build), "--config", "Release", "-j", jobs, "--target", "llama-server"],
        cwd=source,
        task="build llama-server",
    )
    built = _built_server(build)
    dest_dir = cache_bin()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "llama-server"
    _install_runtime(built, dest_dir)
    dest.chmod(0o755)
    version = _version([str(dest)])
    if not version:
        raise tome_error(
            "install llama.cpp",
            f"{dest} was copied but did not run",
            "llama-server --version to succeed after install",
            "the installed binary needs its shared libraries beside it in ~/.cache/tomefile/bin",
        )
    print(f"installed {dest}", file=sys.stderr)
    print(version, file=sys.stderr)
    return dest


def _server_candidates() -> list[Path]:
    return _named_candidates("llama-server")


def _app_candidates() -> list[Path]:
    return _named_candidates("llama")


def _named_candidates(name: str) -> list[Path]:
    found: list[Path] = []
    which = shutil.which(name)
    if which:
        found.append(Path(which))
    extras = [
        cache_bin() / name,
        Path.home() / ".local" / "bin" / name,
        Path(sys.argv[0]).resolve().parent / name,
    ]
    for path in extras:
        if path not in found:
            found.append(path)
    return found


def _first_file(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def _sqlite_vec_status() -> str:
    try:
        import sqlite_vec
    except Exception as exc:
        return f"missing ({exc})"
    version = getattr(sqlite_vec, "__version__", "ok")
    return str(version)


def llama_env(command: list[str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    binary = Path((command or find_llama())[0]).resolve()
    lib_dir = str(binary.parent)
    for key in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        current = env.get(key, "")
        env[key] = lib_dir if not current else f"{lib_dir}{os.pathsep}{current}"
    return env


def _install_runtime(built: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for stale in dest_dir.iterdir():
        if stale.name == "llama-server" or _runtime_library(stale):
            stale.unlink()
    shutil.copy2(built, dest_dir / "llama-server")
    for item in built.parent.iterdir():
        if item.name == built.name or not _runtime_library(item):
            continue
        target = dest_dir / item.name
        if item.is_symlink():
            target.symlink_to(os.readlink(item))
        else:
            shutil.copy2(item, target)


def _runtime_library(path: Path) -> bool:
    name = path.name
    return (
        path.is_file() or path.is_symlink()
    ) and (
        name.endswith(".dylib")
        or name.endswith(".dll")
        or name.endswith(".so")
        or ".so." in name
        or ".dylib." in name
    )


def _version(command: list[str]) -> str:
    try:
        result = subprocess.run(
            [*command, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            env=llama_env(command),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode != 0:
        return ""
    text = (result.stdout or result.stderr).strip()
    if not text:
        return ""
    line = text.splitlines()[0]
    return line.removeprefix("version:").strip()


def _require_build_tools() -> None:
    missing = [name for name in ("git", "cmake") if shutil.which(name) is None]
    if _compiler() is None:
        missing.append("a C++ compiler")
    if missing:
        raise tome_error(
            "install llama.cpp",
            "missing " + ", ".join(missing),
            "git, cmake, and a C++ compiler on PATH",
            "tomefile install-llama clones llama.cpp and builds llama-server on this machine",
        )


def _require_cuda_toolkit() -> None:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise tome_error(
            "install llama.cpp",
            "nvcc is not on PATH",
            "the NVIDIA CUDA toolkit with nvcc",
            "tomefile install-llama --cuda builds llama.cpp with GGML_CUDA",
        )
    _warn_cuda_mismatch(nvcc)


def _warn_cuda_mismatch(nvcc: str) -> None:
    toolkit = _cuda_toolkit_version(nvcc)
    driver = _cuda_driver_version()
    if toolkit and driver and toolkit.split(".")[0] != driver.split(".")[0]:
        print(
            f"warning: nvcc reports CUDA {toolkit}, while the driver reports CUDA {driver}",
            file=sys.stderr,
        )


def _cuda_toolkit_version(nvcc: str) -> str:
    try:
        result = subprocess.run(
            [nvcc, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    for line in text.splitlines():
        marker = "release "
        if marker in line:
            return line.split(marker, 1)[1].split(",", 1)[0].strip()
    return ""


def _cuda_driver_version() -> str:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return ""
    try:
        result = subprocess.run(
            [smi],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    marker = "CUDA Version: "
    if marker not in text:
        return ""
    return text.split(marker, 1)[1].split()[0].strip()


def _compiler() -> str | None:
    for name in ("c++", "g++", "clang++"):
        if shutil.which(name):
            return name
    if platform.system() == "Darwin" and shutil.which("xcrun"):
        return "xcrun"
    return None


def _fetch_source(source: Path) -> None:
    source.parent.mkdir(parents=True, exist_ok=True)
    if (source / ".git").is_dir():
        _run(["git", "fetch", "--depth", "1", "origin"], cwd=source, task="update llama.cpp")
        _run(["git", "checkout", "--force", "FETCH_HEAD"], cwd=source, task="update llama.cpp")
        return
    if source.exists():
        shutil.rmtree(source)
    _run(
        ["git", "clone", "--depth", "1", REPO, str(source)],
        cwd=source.parent,
        task="download llama.cpp",
    )


def _built_server(build: Path) -> Path:
    candidates = [
        build / "bin" / "llama-server",
        build / "bin" / "Release" / "llama-server",
        build / "llama-server",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise tome_error(
        "install llama.cpp",
        "the build finished but llama-server was not found",
        "build/bin/llama-server after cmake --build",
        "the llama.cpp build did not produce the server binary",
    )


def _run(command: list[str], *, cwd: Path, task: str) -> None:
    print(" ".join(command), file=sys.stderr)
    try:
        subprocess.run(command, cwd=cwd, check=True)
    except FileNotFoundError as exc:
        raise tome_error(
            "install llama.cpp",
            f"{command[0]} is not on PATH",
            f"{command[0]} installed and available",
            f"{task} needs {command[0]}",
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise tome_error(
            "install llama.cpp",
            f"{task} failed with exit code {exc.returncode}",
            "git, cmake, and the C++ build to finish without errors",
            "llama-server cannot be installed until that command succeeds",
        ) from exc
