<p align="center">
  <img src="docs/readme/amafloat-avatar.webp" width="120" height="120" alt="AmaFloat project emblem">
</p>

<h1 align="center">Security Policy</h1>

<p align="center"><strong>Model files are untrusted input. We treat parser and kernel bugs seriously.</strong></p>

<p align="center">
  <a href="#supported">Supported Versions</a> ·
  <a href="#reporting">Reporting</a> ·
  <a href="#scope">Scope</a> ·
  <a href="#process">Process</a>
</p>

---

<a id="supported"></a>

## 🛡️ Supported Versions

AmaFloat is in early development (`0.x`). Security fixes are made on the latest `master` only.

| Version | Supported |
| :--- | :---: |
| `master` (latest) | ✅ |
| Older commits / forks | ❌ |

---

<a id="reporting"></a>

## 🔒 Reporting a Vulnerability

> [!IMPORTANT]
> **Do not open a public issue, discussion or pull request for security problems.**

Report privately through GitHub:

1. Go to the [**Security** tab](https://github.com/AmaLS367/AmaFloat/security) of the repository.
2. Click **Report a vulnerability** to open a private advisory.

Please include:

- A description of the issue and its impact.
- The affected component (`amafloat-core`, `amafloat-cli`, `amafloat-engine`, `amafloat-gpu`, `mistral.rs` integration) and commit hash.
- Steps to reproduce, ideally a minimal crafted `.amaf` / `.safetensors` file or a code snippet.
- OS, GPU, driver and CUDA / Vulkan versions if the issue is in a kernel.

---

<a id="scope"></a>

## 🎯 Scope

AmaFloat loads model files that users download from the internet, so anything a **malicious model file** can trigger is in scope:

| In scope | Examples |
| :--- | :--- |
| 📦 **Container & parsers** | Out-of-bounds reads / writes, integer overflows, panics or unbounded allocations from crafted `.amaf` headers, Huffman tables or safetensors metadata |
| ⚡ **GPU kernels** | Out-of-bounds device memory access caused by crafted tensor shapes, bitstream offsets or code lengths in CUDA, Vulkan or Metal kernels |
| 🧩 **`unsafe` Rust** | Memory-safety bugs in `unsafe` blocks, FFI and memory-mapped file handling |
| 🎯 **Silent corruption** | A crafted file that passes `verify` but decodes to different weights |

| Out of scope | |
| :--- | :--- |
| Bugs in third-party dependencies (candle, cudarc, mistral.rs, GPU drivers) | Report them upstream; we will still update the dependency |
| Harmful or biased *outputs* of a model run through AmaFloat | AmaFloat reproduces the original weights exactly |
| Denial of service by asking to load a model larger than available memory | Expected behavior |

---

<a id="process"></a>

## ⏱️ Process

| Step | Target time |
| :--- | :--- |
| Acknowledge the report | within **3 days** |
| Initial assessment and severity | within **7 days** |
| Fix or mitigation for confirmed issues | as soon as possible, typically within **30 days** |

After a fix lands, a GitHub Security Advisory is published. Reporters are credited in the advisory unless they ask to stay anonymous.

This is a small open-source project maintained in spare time; the times above are goals, not guarantees. Thank you for helping keep AmaFloat and its users safe.
