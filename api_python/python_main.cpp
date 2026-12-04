// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "qd_helpers_python.hpp" // integer casters before any use

namespace py = pybind11;

void quadriga_lib_arrayant(py::module_ &m);
void quadriga_lib_channel(py::module_ &m);
void quadriga_lib_gbsm(py::module_ &m);
void quadriga_lib_layout(py::module_ &m);
void quadriga_lib_RTtools(py::module_ &m);
void quadriga_lib_sos(py::module_ &m);
void quadriga_lib_tools(py::module_ &m);

#include "qpy_version.cpp"

PYBIND11_MODULE(quadriga_lib, m)
{
    py::module_ arrayant = m.def_submodule("arrayant", "Antennas, transducers and patterns");
    quadriga_lib_arrayant(arrayant);

    py::module_ channel = m.def_submodule("channel", "Channel data, processing and generators");
    quadriga_lib_channel(channel);

    py::module_ tools = m.def_submodule("tools", "Miscellaneous / Tools");
    quadriga_lib_tools(tools);

    py::module_ RTtools = m.def_submodule("RTtools", "Site-Specific Simulation Tools");
    quadriga_lib_RTtools(RTtools);

    py::module_ sos = m.def_submodule("sos", "Sum-of-sinusoids random number generator");
    quadriga_lib_sos(sos);

    py::module_ gbsm = m.def_submodule("gbsm", "Geometry-based stochastic model");
    quadriga_lib_gbsm(gbsm);

    py::module_ layout = m.def_submodule("layout", "Network layouts and mobility");
    quadriga_lib_layout(layout);
  
    m.def("components", &components);

    m.def("version", &version);
}
