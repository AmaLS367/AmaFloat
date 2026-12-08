"""Rewrite amafloat.metal as C++ for the CPU emulator (metal_emu.h).

usage: msl2cpp.py amafloat.metal out.cpp
"""
import re
import sys

src = open(sys.argv[1]).read()
s = src.replace("#include <metal_stdlib>", '#include "metal_emu.h"').replace("using namespace metal;", "")
# Function constant -> global set by the harness.
s = re.sub(r"constant bool HX \[\[function_constant\(0\)\]\];\n", "", s)
s = s.replace("constant bool HX_ = is_function_constant_defined(HX) && HX;", "extern bool HX_;")
# Explicit instantiations: drop the host_name attribute and the kernel keyword.
s = re.sub(r"template \[\[host_name\(\"\w+\"\)\]\] kernel", "template", s)
# Attributes on parameters.
s = re.sub(r"\s*\[\[[a-z_]+(\(\d+\))?\]\]", "", s)
# Threadgroup arrays declared in kernel bodies are shared by the threadgroup.
s = re.sub(r"^(\s*)threadgroup (\w+) (\w+)\[", r"\1static \2 \3[", s, flags=re.M)
s = re.sub(r"\bthreadgroup\b ", "", s)
s = re.sub(r"\b(device|thread|kernel)\b ", "", s)
s = re.sub(r"\bconstant (\w+)&", r"const \1&", s)
open(sys.argv[2], "w").write(s)
