# This Makefile is for Linux (GCC) and macOS on Apple Silicon (Apple Clang, with libomp from Homebrew)

# bash with pipefail, so a recipe that pipes into tee (the deb builds) fails when the command before the pipe fails
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

# Set Armadillo sources
arma_internal = OFF
static_lib = ON
shared_lib = OFF
octave = ON
matlab = ON
python = ON
avx2 = ON
cuda = OFF
tests = OFF

# MATLAB interface: switched off when MATLAB is not on the PATH; matlab=ON on the command line keeps it on
ifeq ($(origin matlab),file)
  ifeq ($(shell command -v matlab 2>/dev/null),)
    matlab = OFF
  endif
endif

# Linux or Darwin (macOS), and the number of CPUs
OS_NAME := $(shell uname -s)
N_CPU := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu)

# Limits of the package builds, for a machine with 32 CPUs. At most three builds run at once, or the memory runs out:
# first three aarch64 wheels, then the other two beside the x86_64 packages, which are built one after another.
# --memory-swap is memory plus swap: the containers don't swap.
PACKAGE_JOBS = 24
WHEEL_CONTAINER = CIBW_CONTAINER_ENGINE="docker; create_args: --cpuset-cpus=0-23 --memory=24g --memory-swap=24g"

# Compiler: on macOS the system default (Apple Clang). On Linux, MATLAB loads only MEX files built with GCC 12 or older
# (it ships an older libstdc++), so GCC 12 when the MATLAB interface is built; otherwise the compiler of an active conda
# environment, or the system default.
# gcc_version=<n> selects gcc-<n>, gcc_version= the default compiler. Note: NVCC max is 13
ifeq ($(matlab)-$(OS_NAME),ON-Linux)
  gcc_version ?= 12
endif

ifeq ($(OS_NAME),Darwin)
  CMAKE_BUILD_DIR = build_macos
else
  CMAKE_BUILD_DIR = build_linux
endif
ASAN_BUILD_DIR = $(CMAKE_BUILD_DIR)_asan
CLANG_BUILD_DIR = $(CMAKE_BUILD_DIR)_clang

# Fuzzing (tests/fuzzing/README.md): build folder; output folder with the corpus kept between runs and the reports
# (not removed by "make clean"); run time; parallel processes
FUZZ_BUILD_DIR = $(CMAKE_BUILD_DIR)_fuzz
FUZZ_DIR = $(CMAKE_BUILD_DIR)_fuzz_out
FUZZ_TIME = 10m
FUZZ_JOBS = $(N_CPU)
FUZZ_CC = clang
FUZZ_CXX = clang++

# Build tool: Ninja if installed, else Make (override with USE_NINJA=0/1). Switching tools needs "make clean".
USE_NINJA ?= $(if $(shell command -v ninja),1,0)
ifeq ($(USE_NINJA),1)
  CMAKE_GENERATOR_ARG = -G Ninja
else
  BUILD_TOOL_ARGS = -- --no-print-directory
endif

# Location where pip-installable packages live
PYTHON_SITE_PACKAGES := $(shell python3 -c "import sysconfig, pathlib, json; print(sysconfig.get_paths()['purelib'])")


# Autodetect Octave
OCTAVE_VERSION := $(shell mkoctfile -v 2>/dev/null)

# Get Quadriga-Lib version
QUADRIGA_VERSION := $(shell sed -n 's/.*define QUADRIGA_LIB_VERSION_STR "\([^"]*\)".*/\1/p' include/quadriga_lib.hpp)

# Matlab
MATLAB_BIN = matlab

ifneq ($(gcc_version),)
  CMAKE_CXX_ARG = -D CMAKE_C_COMPILER=gcc-$(gcc_version) -D CMAKE_CXX_COMPILER=g++-$(gcc_version)
  ifeq ($(shell command -v g++-$(gcc_version) 2>/dev/null),)
    $(warning g++-$(gcc_version) not found: install it, build without MATLAB (matlab=OFF) or select another compiler (gcc_version=))
  endif
else ifneq ($(and $(CONDA_PREFIX),$(wildcard $(CONDA_PREFIX)/bin/g++)),)
  CMAKE_CXX_ARG = -D CMAKE_C_COMPILER=$(CONDA_PREFIX)/bin/gcc -D CMAKE_CXX_COMPILER=$(CONDA_PREFIX)/bin/g++
endif

all:
	cmake -B $(CMAKE_BUILD_DIR) $(CMAKE_GENERATOR_ARG) -D CMAKE_INSTALL_PREFIX=. $(CMAKE_CXX_ARG) \
		-D ENABLE_MATLAB=$(matlab) \
		-D ENABLE_OCTAVE=$(octave) \
		-D ENABLE_MEX_DOC=$(python) \
		-D ENABLE_PYTHON=$(python) \
		-D ENABLE_TESTS=$(tests) \
		-D ARMA_EXT=$(arma_internal) \
		-D ENABLE_AVX2=$(avx2) \
		-D ENABLE_CUDA=$(cuda) \
		-D ENABLE_STATIC_LIB=$(static_lib) \
		-D ENABLE_SHARED_LIB=$(shared_lib)
	cmake --build $(CMAKE_BUILD_DIR) --parallel $(N_CPU) $(BUILD_TOOL_ARGS)
	cmake --install $(CMAKE_BUILD_DIR)

python:
	cmake -B $(CMAKE_BUILD_DIR) $(CMAKE_GENERATOR_ARG) -D CMAKE_INSTALL_PREFIX=. $(CMAKE_CXX_ARG) \
		-D ENABLE_MATLAB=OFF \
		-D ENABLE_OCTAVE=OFF \
		-D ENABLE_MEX_DOC=OFF \
		-D ENABLE_PYTHON=ON \
		-D ENABLE_TESTS=OFF \
		-D ARMA_EXT=$(arma_internal) \
		-D ENABLE_AVX2=$(avx2) \
		-D ENABLE_CUDA=OFF \
		-D ENABLE_STATIC_LIB=ON \
		-D ENABLE_SHARED_LIB=OFF
	cmake --build $(CMAKE_BUILD_DIR) --parallel $(N_CPU) $(BUILD_TOOL_ARGS)
	cmake --install $(CMAKE_BUILD_DIR)

python_install: python
	@so=$$(ls lib/quadriga_lib.cpython*.so 2>/dev/null | head -1); \
	if [ -z "$$so" ]; then echo "Error: quadriga_lib python package not found in lib/"; exit 1; fi; \
	echo "Installing $$(basename $$so) into $(PYTHON_SITE_PACKAGES)"; \
	cp "$$so" "$(PYTHON_SITE_PACKAGES)/"

# Tests: builds and installs as "make" does, with Catch2 and the test binary in the same build, then runs the tests
test: tests = ON
test:   all moxunit-lib
	bash tests/check_avx2_objects.sh $(CMAKE_BUILD_DIR)
	bash tests/check_mex_symbol_versions.sh $(CMAKE_BUILD_DIR)
	bash tests/check_exports.sh $(CMAKE_BUILD_DIR)
	bash tests/check_mex_call_qd.sh
	bash tests/check_omp_regions.sh
	OMP_WAIT_POLICY=$${OMP_WAIT_POLICY:-passive} time $(CMAKE_BUILD_DIR)/test_bin
ifeq ($(octave),ON)
ifneq ($(OCTAVE_VERSION),)
	@# CMake leaves the Octave interface out for Octave older than 8.4
	if [ -f +quadriga_lib/version.mex ]; then time octave --eval "cd tests; quadriga_lib_mex_tests;"; \
	else echo "No Octave MEX files (Octave 8.4 or later needed): Octave tests skipped"; fi
endif
endif
ifeq ($(matlab),ON)
	time $(MATLAB_BIN) -batch "run('tests/quadriga_lib_mex_tests.m');"
endif
ifeq ($(python),ON)
	if ls lib/quadriga_lib.cpython*.so >/dev/null 2>&1; then \
		PYTHONPATH=$(CURDIR)/lib python3 -m pytest tests/python_tests -x -s; \
	fi
endif

python_test: 
	PYTHONPATH=$(CURDIR)/lib python3 -m pytest tests/python_tests -x -s

# C++ tests under AddressSanitizer and UndefinedBehaviorSanitizer, in their own build folder. Stops at the first report.
# TEST_ARGS is passed to test_bin (e.g. TEST_ARGS='"qd_arrayant*"'). ASAN_OPTIONS and UBSAN_OPTIONS from the
# environment replace the defaults.
test-asan:
	cmake -B $(ASAN_BUILD_DIR) $(CMAKE_GENERATOR_ARG) $(CMAKE_CXX_ARG) \
		-D CMAKE_INSTALL_PREFIX=$(CURDIR) \
		-D ENABLE_SANITIZERS=ON \
		-D ENABLE_TESTS=ON \
		-D ENABLE_MATLAB=OFF \
		-D ENABLE_OCTAVE=OFF \
		-D ENABLE_MEX_DOC=OFF \
		-D ENABLE_PYTHON=OFF \
		-D ARMA_EXT=$(arma_internal) \
		-D ENABLE_AVX2=$(avx2) \
		-D ENABLE_CUDA=OFF \
		-D ENABLE_STATIC_LIB=ON \
		-D ENABLE_SHARED_LIB=OFF
	cmake --build $(ASAN_BUILD_DIR) --target test_bin --parallel $(N_CPU) $(BUILD_TOOL_ARGS)
	bash tests/check_avx2_objects.sh $(ASAN_BUILD_DIR)
	OMP_WAIT_POLICY=$${OMP_WAIT_POLICY:-passive} \
		ASAN_OPTIONS=$${ASAN_OPTIONS:-detect_leaks=1:halt_on_error=1} \
		UBSAN_OPTIONS=$${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1} \
		time $(ASAN_BUILD_DIR)/test_bin $(TEST_ARGS)
.PHONY: test-asan

# C++ tests with another compiler, standard library and rounding, in their own build folder: Clang, libc++ and fused
# multiply-add in all files (as compilers for ARM use it), without the AVX2 kernels. Finds tests and code that depend on
# the last digits. Needs the packages clang, libc++-dev, libc++abi-dev and libomp-dev (Debian and Ubuntu). TEST_ARGS is
# passed to test_bin.
test-clang:
	cmake -B $(CLANG_BUILD_DIR) $(CMAKE_GENERATOR_ARG) \
		-D CMAKE_C_COMPILER=clang \
		-D CMAKE_CXX_COMPILER=clang++ \
		-D CMAKE_CXX_FLAGS="-stdlib=libc++ $(if $(filter x86_64,$(shell uname -m)),-mfma)" \
		-D CMAKE_INSTALL_PREFIX=$(CURDIR) \
		-D ENABLE_TESTS=ON \
		-D ENABLE_MATLAB=OFF \
		-D ENABLE_OCTAVE=OFF \
		-D ENABLE_MEX_DOC=OFF \
		-D ENABLE_PYTHON=OFF \
		-D ARMA_EXT=$(arma_internal) \
		-D ENABLE_AVX2=OFF \
		-D ENABLE_CUDA=OFF \
		-D ENABLE_STATIC_LIB=ON \
		-D ENABLE_SHARED_LIB=OFF
	cmake --build $(CLANG_BUILD_DIR) --target test_bin --parallel $(N_CPU) $(BUILD_TOOL_ARGS)
	OMP_WAIT_POLICY=$${OMP_WAIT_POLICY:-passive} time $(CLANG_BUILD_DIR)/test_bin $(TEST_ARGS)
.PHONY: test-clang

# Fuzz targets of tests/fuzzing with libFuzzer, in their own build folder; tests/fuzzing/README.md. FUZZ_ARGS is
# passed to run.py (e.g. FUZZ_ARGS='--targets fz_qdant fz_obj').
test-fuzz:
	cmake -B $(FUZZ_BUILD_DIR) $(CMAKE_GENERATOR_ARG) \
		-D CMAKE_C_COMPILER=$(FUZZ_CC) \
		-D CMAKE_CXX_COMPILER=$(FUZZ_CXX) \
		-D ENABLE_FUZZING=ON \
		-D ENABLE_TESTS=OFF \
		-D ENABLE_MATLAB=OFF \
		-D ENABLE_OCTAVE=OFF \
		-D ENABLE_MEX_DOC=OFF \
		-D ENABLE_PYTHON=OFF \
		-D ARMA_EXT=$(arma_internal) \
		-D ENABLE_AVX2=$(avx2) \
		-D ENABLE_CUDA=OFF \
		-D ENABLE_STATIC_LIB=ON \
		-D ENABLE_SHARED_LIB=OFF
	cmake --build $(FUZZ_BUILD_DIR) --target fuzz_targets --parallel $(N_CPU) $(BUILD_TOOL_ARGS)
	python3 tests/fuzzing/run.py --build-dir $(FUZZ_BUILD_DIR) --out $(FUZZ_DIR) --time $(FUZZ_TIME) --jobs $(FUZZ_JOBS) $(FUZZ_ARGS)
.PHONY: test-fuzz

# Documentation: docs_builder/README.md and website_builder/README.md
docs:
	python3 docs_builder/build.py docs
website:
	@test -f website_builder/build.py || { echo "make website: website_builder/ is not part of the source package; build the website from a git clone"; exit 1; }
	python3 website_builder/build.py website
.PHONY: docs website

# Tutorial notebooks: tutorials/README.md; runs them into tutorials/executed/, in parallel (JOBS=4 by default)
tutorials:
	$(MAKE) -C tutorials
.PHONY: tutorials

moxunit-lib:
	- rm -rf external/MOxUnit-master
	unzip external/MOxUnit.zip -d external/

# Build source package from committed release; docs/ is not tracked, so a fresh build is added to the zip
package: docs
	mkdir -p release
	git archive --format=zip --prefix=quadriga_lib_$(QUADRIGA_VERSION)/ -o release/quadriga_lib_$(QUADRIGA_VERSION).zip HEAD
	rm -rf release/package_docs && mkdir -p release/package_docs/quadriga_lib_$(QUADRIGA_VERSION)
	cp -r docs release/package_docs/quadriga_lib_$(QUADRIGA_VERSION)/
	cd release/package_docs && zip -qr ../quadriga_lib_$(QUADRIGA_VERSION).zip quadriga_lib_$(QUADRIGA_VERSION)/docs
	rm -rf release/package_docs

# Build dirty package for testing - do not publish these!
package_dirty: clean
	mkdir -p release
	- rm release/quadriga_lib_$(QUADRIGA_VERSION).zip
	zip -r release/quadriga_lib_$(QUADRIGA_VERSION).zip . -x '.git/*' -x 'release/*' -x 'website/*'

# Python targets:
#
# PyPI packaging requires conda env "quadriga-pip": 
#   sudo apt install qemu-user-binfmt-hwe binfmt-support
#   conda create --name quadriga-pip -c conda-forge python=3.14 numpy cmake compilers make pytest pip
#   conda activate quadriga-pip
#   pip install scikit-build-core build twine "cibuildwheel>=4.3.5"
#
# Publishing:
#   twine upload --repository testpypi --skip-existing dist/*.tar.gz wheelhouse/*.whl
#   twine upload dist/*.tar.gz wheelhouse/*.whl

pip-sdist:
	python3 -m build --sdist
	pip install dist/quadriga_lib-*.tar.gz
	python3 -c "import quadriga_lib; print(quadriga_lib.components())"
	OMP_WAIT_POLICY=passive python3 -m pytest tests/python_tests -x -s
	pip uninstall -y quadriga-lib

pip-x86:
	@ls wheelhouse/quadriga_lib-$(QUADRIGA_VERSION)-*x86_64.whl 1>/dev/null 2>&1 || \
		$(WHEEL_CONTAINER) CIBW_ENVIRONMENT="CMAKE_BUILD_PARALLEL_LEVEL=$(PACKAGE_JOBS)" cibuildwheel --platform linux 2>&1 | tee build_pip_x86.log

# The OpenBLAS of numpy 2.5 multiplies matrices wrongly with its SME kernels in the QEMU emulation: the tests use ARMV8
CIBW_AARCH64_COMMON = $(WHEEL_CONTAINER) CIBW_ARCHS="aarch64" \
	CIBW_TEST_ENVIRONMENT="OMP_WAIT_POLICY=passive OPENBLAS_CORETYPE=ARMV8" \
	CIBW_ENVIRONMENT='CMAKE_GENERATOR="Unix Makefiles" CMAKE_BUILD_PARALLEL_LEVEL="$(PACKAGE_JOBS)"'

pip-aarch64-cp311:
	@ls wheelhouse/quadriga_lib-$(QUADRIGA_VERSION)-cp311-*aarch64.whl 1>/dev/null 2>&1 || \
		$(CIBW_AARCH64_COMMON) CIBW_BUILD="cp311-manylinux_aarch64" cibuildwheel --platform linux 2>&1 | tee build_pip_aarch64_cp311.log

pip-aarch64-cp312:
	@ls wheelhouse/quadriga_lib-$(QUADRIGA_VERSION)-cp312-*aarch64.whl 1>/dev/null 2>&1 || \
		$(CIBW_AARCH64_COMMON) CIBW_BUILD="cp312-manylinux_aarch64" cibuildwheel --platform linux 2>&1 | tee build_pip_aarch64_cp312.log

pip-aarch64-cp313:
	@ls wheelhouse/quadriga_lib-$(QUADRIGA_VERSION)-cp313-*aarch64.whl 1>/dev/null 2>&1 || \
		$(CIBW_AARCH64_COMMON) CIBW_BUILD="cp313-manylinux_aarch64" cibuildwheel --platform linux 2>&1 | tee build_pip_aarch64_cp313.log

pip-aarch64-cp314:
	@ls wheelhouse/quadriga_lib-$(QUADRIGA_VERSION)-cp314-*aarch64.whl 1>/dev/null 2>&1 || \
		$(CIBW_AARCH64_COMMON) CIBW_BUILD="cp314-manylinux_aarch64" cibuildwheel --platform linux 2>&1 | tee build_pip_aarch64_cp314.log

pip-aarch64-cp315:
	@ls wheelhouse/quadriga_lib-$(QUADRIGA_VERSION)-cp315-*aarch64.whl 1>/dev/null 2>&1 || \
		$(CIBW_AARCH64_COMMON) CIBW_BUILD="cp315-manylinux_aarch64" cibuildwheel --platform linux 2>&1 | tee build_pip_aarch64_cp315.log

pip: pip-sdist 
	$(MAKE) -j3 pip-aarch64-cp311 pip-aarch64-cp312 pip-aarch64-cp313
	$(MAKE) -j3 pip-aarch64-cp314 pip-aarch64-cp315 pip-x86

# Ubuntu targets:
DEB_NOBLE := quadriga-lib_$(QUADRIGA_VERSION)-1+noble_amd64.deb
release/$(DEB_NOBLE):
	mkdir -p release
	docker build --build-arg UBUNTU_VERSION=24.04 --build-arg JOBS=$(PACKAGE_JOBS) --progress=plain -f Dockerfile.ubuntu -t quadriga-deb-noble . 2>&1 | tee build_noble.log
	docker run --rm -v /tmp/quadriga_docker_out/noble:/out quadriga-deb-noble
	cp /tmp/quadriga_docker_out/noble/$(DEB_NOBLE) release/

DEB_RECOLUTE := quadriga-lib_$(QUADRIGA_VERSION)-1+resolute_amd64.deb
release/$(DEB_RECOLUTE):
	mkdir -p release
	docker build --build-arg UBUNTU_VERSION=26.04 --build-arg JOBS=$(PACKAGE_JOBS) --progress=plain -f Dockerfile.ubuntu -t quadriga-deb-resolute . 2>&1 | tee build_resolute.log
	docker run --rm -v /tmp/quadriga_docker_out/resolute:/out quadriga-deb-resolute
	cp /tmp/quadriga_docker_out/resolute/$(DEB_RECOLUTE) release/

deb-noble:  release/$(DEB_NOBLE)
deb-resolute: release/$(DEB_RECOLUTE)

deb: 
	$(MAKE) deb-noble
	$(MAKE) deb-resolute

# Release
release:
	test -z "$$(git status --porcelain --untracked-files=no)" || { echo "uncommitted changes: commit before a release"; exit 1; }
	$(MAKE) package
	$(MAKE) pip-sdist
	$(MAKE) -j3 pip-aarch64-cp311 pip-aarch64-cp312 pip-aarch64-cp313
	$(MAKE) -j3 pip-aarch64-cp314 pip-aarch64-cp315 release-x86
.PHONY: release

release-x86:
	$(MAKE) pip-x86
	$(MAKE) deb
.PHONY: release-x86

clean:
	- rm -rf $(CMAKE_BUILD_DIR)
	- rm -rf $(ASAN_BUILD_DIR)
	- rm -rf $(CLANG_BUILD_DIR)
	- rm -rf $(FUZZ_BUILD_DIR)
	- rm +quadriga_lib/*.mex
	- rm +quadriga_lib/*.mexa64
	- rm +quadriga_lib/*.mexmaca64
	- rm release/*.deb
	- rm release/quadriga_lib-$(QUADRIGA_VERSION).zip
	- rm wheelhouse/*x86_64.whl
	- rm wheelhouse/*aarch64.whl
	- rm lib/*.a
	- rm lib/*.so
	- rm lib/*.dylib
	- rm *.obj
	- rm tests/test_bin
	- rm tests/test.exe
	- rm -rf tests/python_tests/__pycache__
	- rm -rf .pytest_cache
	- rm -rf tests/.pytest_cache
	- rm *.hdf5
	- rm *.egg-info
	- rm build*.log	
	- rm -rf dist

tidy:   clean
	- rm -rf build*
	- rm version.tmp
	- rm -rf +quadriga_lib
	- rm -rf release
	- rm -rf lib
	- rm -rf wheelhouse 
	- rm -rf external/MOxUnit-master
	- rm -rf website
	- $(MAKE) -C tutorials clean
	- find docs_builder website_builder tutorials \( -name __pycache__ -o -name .ipynb_checkpoints \) -type d -prune -exec rm -rf {} +
	