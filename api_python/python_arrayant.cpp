// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "qd_helpers_python.hpp" // integer casters before any use

namespace py = pybind11;

#include "qpy_arrayant_ops.cpp"
#include "qpy_arrayant_io.cpp"
#include "qpy_arrayant_generate.cpp"
#include "qpy_arrayant_interpolate.cpp"

void quadriga_lib_arrayant(py::module_ &m)
{
    m.def("calc_beamwidth", &calc_beamwidth,
          py::arg("arrayant"),
          py::kw_only(),
          py::arg("i_element") = py::none(),
          py::arg("threshold_dB") = 3.010299956639812,
          py::arg("strict") = py::none());

    m.def("calc_directivity", &calc_directivity,
          py::arg("arrayant"),
          py::kw_only(),
          py::arg("i_element") = py::none(),
          py::arg("strict") = py::none());

    m.def("calc_aperture", &calc_aperture,
          py::arg("arrayant"),
          py::kw_only(),
          py::arg("strict") = py::none());

    m.def("apply_port_weights", &apply_port_weights,
          py::arg("arrayant"),
          py::kw_only(),
          py::arg("freq_new") = py::none(),
          py::arg("azimuth_grid") = py::none(),
          py::arg("elevation_grid") = py::none(),
          py::arg("propagation_speed") = 299792458.0,
          py::arg("center_ports") = false,
          py::arg("strict") = py::none());

    m.def("join_arrays", &join_arrays,
          py::arg("arrayant1"),
          py::arg("arrayant2"),
          py::kw_only(),
          py::arg("strict") = py::none());

    m.def("copy_element", &copy_element,
          py::arg("arrayant"),
          py::arg("i_source").none(false),
          py::arg("i_target").none(false),
          py::kw_only(),
          py::arg("strict") = py::none());

    m.def("export_pattern_obj", &export_pattern_obj,
          py::arg("fn"),
          py::arg("arrayant"),
          py::kw_only(),
          py::arg("directivity_range_dB") = 30.0,
          py::arg("colormap") = "jet",
          py::arg("object_radius") = 1.0,
          py::arg("icosphere_n_div") = 4,
          py::arg("i_element") = py::none(),
          py::arg("i_freq") = 0,
          py::arg("strict") = py::none());

    m.def("generate_antenna", &generate_antenna,
          py::arg("type"),
          py::arg("res") = NAN,
          py::kw_only(),
          py::arg("center_freq") = 299792458.0,
          py::arg("element") = py::none(),
          py::arg("panel") = py::none(),
          py::arg("spacing") = py::none(),
          py::arg("pol") = py::none(),
          py::arg("ports") = py::none(),
          py::arg("steer") = py::none(),
          py::arg("device_size") = py::none(),
          py::arg("locations") = py::none(),
          py::arg("grip") = 0,
          py::arg("pattern") = py::none(),
          py::arg("apply_weights") = false,
          py::arg("strict") = py::none());

    m.def("generate_irs", &generate_irs,
          py::kw_only(),
          py::arg("res") = 5.0,
          py::arg("center_freq") = 299792458.0,
          py::arg("element") = py::none(),
          py::arg("panel") = py::none(),
          py::arg("spacing") = py::none(),
          py::arg("pol") = py::none(),
          py::arg("tx_pos") = py::none(),
          py::arg("rx_pos") = py::none(),
          py::arg("irs_pos") = py::none(),
          py::arg("irs_orientation") = py::none(),
          py::arg("gain") = py::none(),
          py::arg("steer_tx") = py::none(),
          py::arg("steer_rx") = py::none());

    m.def("generate_speaker", &generate_speaker,
          py::arg("driver_type") = "piston",
          py::kw_only(),
          py::arg("radius") = 0.05,
          py::arg("lower_cutoff") = 80.0,
          py::arg("upper_cutoff") = 12000.0,
          py::arg("lower_rolloff_slope_dB") = 12.0,
          py::arg("upper_rolloff_slope_dB") = 12.0,
          py::arg("sensitivity_dB") = 85.0,
          py::arg("radiation_type") = "hemisphere",
          py::arg("hor_coverage_deg") = NAN,
          py::arg("ver_coverage_deg") = NAN,
          py::arg("horn_control_freq") = NAN,
          py::arg("baffle_width") = 0.15,
          py::arg("baffle_height") = 0.25,
          py::arg("center_freq") = py::none(),
          py::arg("angular_resolution_deg") = 5.0);

    m.def("interpolate_pattern", &interpolate_pattern,
          py::arg("arrayant").none(false),
          py::arg("azimuth").none(false),
          py::arg("elevation").none(false),
          py::kw_only(),
          py::arg("i_element") = py::none(),
          py::arg("orientation") = py::none(),
          py::arg("element_pos") = py::none(),
          py::arg("freq_new") = py::none(),
          py::arg("dist") = false,
          py::arg("local_angles") = false,
          py::arg("fast_access") = false,
          py::arg("use_kernel") = 0,
          py::arg("strict") = py::none());

    m.def("qdant_read", &qdant_read, py::arg("fn"), py::arg("ids") = py::none());

    m.def("qdant_write", &qdant_write,
          py::arg("fn"),
          py::arg("arrayant"),
          py::arg("id") = 0,
          py::kw_only(),
          py::arg("layout") = py::none(),
          py::arg("strict") = py::none());

    m.def("rotate_pattern", &rotate_pattern,
          py::arg("arrayant"),
          py::arg("orientation").none(false),
          py::kw_only(),
          py::arg("usage") = 0,
          py::arg("i_element") = py::none(),
          py::arg("strict") = py::none());
}
