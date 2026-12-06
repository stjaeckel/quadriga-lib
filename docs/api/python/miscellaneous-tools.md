# Miscellaneous / Tools

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/python_api.html#sec-miscellaneous-tools

| Function | Summary |
| --- | --- |
| [components](#components) | Version numbers of all quadriga-lib sub-components |
| [version](#version) | Version number of quadriga-lib |

---
<a id="components"></a>
## components
Version numbers of all quadriga-lib sub-components

Not in: C++, MATLAB

### Usage:
```python
components = quadriga_lib.components()
```

---
<a id="version"></a>
## version
Version number of quadriga-lib

Also in: [C++](../cpp/miscellaneous-tools.md#quadriga_lib_version) · [MATLAB](../mex/miscellaneous-tools.md#version)

- If Quadriga-Lib was compiled with AVX2 support and the CPU supports intrinsic AVX2 instructions,
  a suffix `_AVX2` is added after the version number

### Usage:
```python
version = quadriga_lib.version()
```
