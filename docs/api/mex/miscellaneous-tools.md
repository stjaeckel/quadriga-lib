# Miscellaneous / Tools

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/mex_api.html#sec-miscellaneous-tools

| Function | Summary |
| --- | --- |
| [version](#version) | Version number of quadriga-lib |

---
<a id="version"></a>
## version
Version number of quadriga-lib

Also in: [C++](../cpp/miscellaneous-tools.md#quadriga_lib_version) · [Python](../python/miscellaneous-tools.md#version)

- If Quadriga-Lib was compiled with AVX2 support and the CPU supports intrinsic AVX2 instructions,
  a suffix `_AVX2` is added after the version number
- If Quadriga-Lib was compiled with CUDA support and a CUDA-capable GPU is available,
  a suffix `_CUDA` is added after the version number

### Usage:
```matlab
version = quadriga_lib.version;
```

### Output:
- **`version`** — Version string (e.g. "0.11.5_AVX2_CUDA")
