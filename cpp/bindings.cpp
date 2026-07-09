#include "StochasticModule.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_stochmod_core, m) {
    m.doc() = "Constrained tau-leap stochastic simulator core";

    py::class_<stochmod::StochasticModule>(m, "StochasticModule")
        .def(py::init<
                 const std::string &,
                 const std::vector<std::string> &,
                 const std::vector<std::string> &,
                 const std::vector<std::string> &,
                 const Eigen::VectorXd &,
                 const Eigen::VectorXd &,
                 const Eigen::VectorXd &,
                 const Eigen::VectorXd &,
                 const Eigen::VectorXi &,
                 const Eigen::VectorXi &,
                 int,
                 int>(),
             py::arg("cache_dir"),
             py::arg("species_ids"),
             py::arg("parameter_ids"),
             py::arg("compartment_ids"),
             py::arg("initial_state"),
             py::arg("parameter_values"),
             py::arg("compartment_sizes"),
             py::arg("stoich_data"),
             py::arg("stoich_indices"),
             py::arg("stoich_indptr"),
             py::arg("n_species"),
             py::arg("n_reactions"))
        .def(
            "run",
            [](stochmod::StochasticModule &self, double start, double stop, double step_size) {
                py::gil_scoped_release release;
                return self.run(start, stop, step_size);
            },
            py::arg("start"),
            py::arg("stop"),
            py::arg("step"))
        .def("update", &stochmod::StochasticModule::update, py::arg("key"), py::arg("value"))
        .def("set_state", &stochmod::StochasticModule::set_state, py::arg("values"))
        .def("set_parameters", &stochmod::StochasticModule::set_parameters, py::arg("values"))
        .def(
            "get_state",
            [](const stochmod::StochasticModule &self) { return self.get_state(); })
        .def(
            "advance",
            [](stochmod::StochasticModule &self, double dt) {
                py::gil_scoped_release release;
                return self.advance(dt);
            },
            py::arg("dt"))
        .def_property_readonly(
            "species_names",
            [](const stochmod::StochasticModule &self) { return self.species_names(); })
        .def_property_readonly(
            "parameter_ids",
            [](const stochmod::StochasticModule &self) { return self.parameter_ids(); })
        .def_property_readonly(
            "initial_state",
            [](const stochmod::StochasticModule &self) { return self.initial_state(); })
        .def_property_readonly(
            "parameter_values",
            [](const stochmod::StochasticModule &self) { return self.parameter_values(); });
}
