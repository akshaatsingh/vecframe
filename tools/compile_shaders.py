"""Compile GLSL compute shaders in src/gpu_vulkan/shaders/*.comp into shaders_spv.hpp."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

SHADERS = [
    ("kGaussHoriz", "gaussian_horiz.comp"),
    ("kGaussVert", "gaussian_vert.comp"),
    ("kBilateral", "bilateral.comp"),
    ("kColorGrade", "color_grade.comp"),
    ("kEnhance", "enhance.comp"),
]


def compile_to_words(compiler: str, comp_path: Path, spv_path: Path) -> list[int]:
    if "glslc" in Path(compiler).name:
        cmd = [compiler, "-O", "--target-env=vulkan1.1", str(comp_path), "-o", str(spv_path)]
    else:
        cmd = [compiler, "-V", "--target-env", "vulkan1.1", str(comp_path), "-o", str(spv_path)]
    subprocess.run(cmd, check=True)
    raw = spv_path.read_bytes()
    if len(raw) % 4 != 0:
        raise RuntimeError(f"Invalid SPIR-V byte length for {spv_path}")
    return [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    shader_dir = root / "src" / "gpu_vulkan" / "shaders"
    out_hpp = root / "src" / "gpu_vulkan" / "shaders_spv.hpp"

    compiler = shutil.which("glslc") or shutil.which("glslangValidator")
    if not compiler:
        print("Neither glslc nor glslangValidator found; leaving existing shaders_spv.hpp", file=sys.stderr)
        return 1

    lines = [
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace deskcam_accel::vulkan_spv {",
        "",
        "inline constexpr bool kHasValidSpv = true;",
        "",
    ]

    for sym, fname in SHADERS:
        comp_path = shader_dir / fname
        spv_path = shader_dir / f"{fname}.spv"
        words = compile_to_words(compiler, comp_path, spv_path)
        spv_path.unlink(missing_ok=True)
        lines.append(f"inline constexpr std::array<uint32_t, {len(words)}> {sym} = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

    lines.append("}  // namespace deskcam_accel::vulkan_spv")
    out_hpp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {out_hpp} using {compiler}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
