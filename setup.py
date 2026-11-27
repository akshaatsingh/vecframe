import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def run(self) -> None:
        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext: CMakeExtension) -> None:
        extdir = Path(self.get_ext_fullpath(ext.name)).parent.resolve()
        extdir.mkdir(parents=True, exist_ok=True)
        build_temp = Path(self.build_temp).resolve()
        build_temp.mkdir(parents=True, exist_ok=True)

        # Compile Vulkan GLSL compute shaders -> SPIR-V header before CMake build
        shader_script = Path(ext.sourcedir) / "tools" / "compile_shaders.py"
        if shader_script.exists():
            subprocess.check_call([sys.executable, str(shader_script)], cwd=ext.sourcedir)

        cfg = "Debug" if self.debug else "Release"
        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DDESKCAM_ENABLE_SIMD=ON",
            "-DDESKCAM_ENABLE_VULKAN=ON",
            "-DDESKCAM_BUILD_PYTHON=ON",
            "-DDESKCAM_BUILD_TESTS=OFF",
            "-DDESKCAM_BUILD_BENCHMARKS=OFF",
        ]

        if shutil.which("ninja"):
            cmake_args += ["-G", "Ninja"]
        if shutil.which("nvcc"):
            cmake_args.append("-DDESKCAM_ENABLE_CUDA=ON")

        try:
            import pybind11

            cmake_args.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")
        except ImportError:
            pass

        build_args = ["--config", cfg, "--target", "_deskcam_accel", "--parallel"]
        subprocess.check_call(["cmake", ext.sourcedir, *cmake_args], cwd=build_temp)
        subprocess.check_call(["cmake", "--build", ".", *build_args], cwd=build_temp)


setup(
    packages=find_packages(include=["deskcam_accel*"]),
    ext_modules=[CMakeExtension("_deskcam_accel")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
