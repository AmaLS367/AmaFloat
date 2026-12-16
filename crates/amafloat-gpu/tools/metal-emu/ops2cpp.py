"""Rewrite one spirv-cross MSL kernel of shaders/ops.comp as C++ for the CPU emulator
(ops_emu.h, ops_emu.cpp).

usage: ops2cpp.py KERNEL.metal OUT.cpp NAME

The kernel becomes `void emu_NAME(const void* pc)` in namespace k_NAME: builtins are read
from the emulated thread's state, specialization constants from emu_spec (constant 0, the
x staging length, also sizes threadgroup arrays: those get EMU_XS_MAX * 4 elements), address
spaces are dropped and threadgroup arrays become thread_local statics (an OS thread runs
one threadgroup's fibers at a time).
"""
import re
import sys

src, out, name = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()

# Preamble: includes and spirv-cross's helpers (ops_emu.h has address-space-free ones).
start = s.index("using namespace metal;") + len("using namespace metal;")
m = re.search(r"^struct _\d+", s[start:], re.M)
assert m, "no struct after the helpers"
s = '#include "ops_emu.h"\n' + s[start + m.start():]

# Specialization constants -> runtime values (macros, the names are unique ids).
runtime = set()
s = re.sub(r"constant (\w+) (_\d+)_tmp \[\[function_constant\((\d)\)\]\];\n", "", s)
def fc(mm):
    runtime.add(mm.group(2))
    return f"#define {mm.group(2)} (({mm.group(1)})emu_spec[IDX_{mm.group(2)}])\n"
s = re.sub(r"constant (\w+) (_\d+) = is_function_constant_defined\(_\d+_tmp\) \? _\d+_tmp : [^;]+;\n", fc, s)
# function_constant indices: recover from the original text.
orig = open(src).read()
for mm in re.finditer(r"constant \w+ (_\d+)_tmp \[\[function_constant\((\d)\)\]\];", orig):
    s = s.replace(f"emu_spec[IDX_{mm.group(1)}]", f"emu_spec[{mm.group(2)}]")
s = re.sub(r"#ifndef SPIRV_CROSS_CONSTANT_ID_0\n#define SPIRV_CROSS_CONSTANT_ID_0 [^\n]*\n#endif\n", "", s)
s = s.replace("SPIRV_CROSS_CONSTANT_ID_0", "emu_spec[0]")
# Global constants that depend on runtime ones become macros too.
changed = True
while changed:
    changed = False
    for mm in list(re.finditer(r"^constant (\w+) (_\d+) = ([^;]+);\n", s, re.M)):
        expr = mm.group(3)
        if "emu_spec" in expr or any(re.search(rf"\b{r}\b", expr) for r in runtime):
            runtime.add(mm.group(2))
            s = s.replace(mm.group(0), f"#define {mm.group(2)} (({mm.group(1)})({expr}))\n")
            changed = True
# Threadgroup arrays sized by a runtime constant: the maximum.
def tg_size(mm):
    return mm.group(1) + ("EMU_XS_MAX * 4" if mm.group(2) in runtime else mm.group(2)) + ">"
s = re.sub(r"(spvUnsafeArray<[\w<>, ]+?, )(_\d+)>", tg_size, s)

# Entry point: builtins from the thread state.
builtins = {
    "threadgroup_position_in_grid": "emu_p->wg",
    "threadgroups_per_grid": "emu_p->nwg",
    "thread_index_in_simdgroup": "emu_p->lane",
    "simdgroup_index_in_threadgroup": "emu_p->sgi",
    "thread_index_in_threadgroup": "emu_p->tid",
    "threads_per_simdgroup": "32u",
}
m = re.search(r"kernel void (\w+)\((.*?)\)\n\{\n", s, re.S)
assert m, "no kernel"
decls = []
for p in [p.strip() for p in m.group(2).split(",")]:
    pm = re.fullmatch(r"(.+?) (\w+) \[\[(\w+)(?:\((\d+)\))?\]\]", p)
    assert pm, p
    ty, var, attr = pm.group(1), pm.group(2), pm.group(3)
    if attr == "buffer":
        t = re.sub(r"\bconstant\b ", "", ty).rstrip("&").strip()
        decls.append(f"    const {t}& {var} = *(const {t}*)pc;")
    else:
        decls.append(f"    {ty} {var} = {builtins[attr]};")
s = s[: m.start()] + f"void emu_{name}(const void* pc)\n{{\n" + "\n".join(decls) + "\n" + s[m.end():]

# Address spaces and attributes.
s = re.sub(r" ?\[\[maybe_unused\]\]", "", s)
s = re.sub(r"\[\[clang::optnone\]\] ", "", s)
s = re.sub(r"^(\s*)threadgroup ", r"\1static thread_local ", s, flags=re.M)
s = re.sub(r"\b(device|thread|threadgroup)\b ", "", s)
s = re.sub(r"^constant ", "static const ", s, flags=re.M)
s = re.sub(r"\bconstant\b ", "", s)
# Barriers fence everything in the emulator: volatile (GLSL coherent) is not needed.
s = re.sub(r"\bvolatile ", "", s)
# MSL float literals are float, C++ ones double.
s = re.sub(r"(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])", r"\1f", s)

s = f"namespace k_{name} {{\n{s}\n}}  // namespace k_{name}\n"
s = '#include "ops_emu.h"\n' + s.replace('#include "ops_emu.h"\n', "", 1)
s += f'extern "C" void emu_{name}(const void* pc) {{ k_{name}::emu_{name}(pc); }}\n'
open(out, "w").write(s)
