#include "heston.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(heston_qmc, m) {
    m.doc() = "Heston QMC risk engine bindings";

    py::class_<heston::HestonParams>(m, "HestonParams")
        .def(py::init<>())
        .def_readwrite("kappa", &heston::HestonParams::kappa)
        .def_readwrite("theta", &heston::HestonParams::theta)
        .def_readwrite("sigma", &heston::HestonParams::sigma)
        .def_readwrite("rho", &heston::HestonParams::rho)
        .def_readwrite("v0", &heston::HestonParams::v0)
        .def_readwrite("rate", &heston::HestonParams::rate);

    py::class_<heston::OptionParams>(m, "OptionParams")
        .def(py::init<>())
        .def_readwrite("spot", &heston::OptionParams::spot)
        .def_readwrite("strike", &heston::OptionParams::strike)
        .def_readwrite("maturity", &heston::OptionParams::maturity)
        .def_readwrite("is_call", &heston::OptionParams::is_call);

    py::class_<heston::SimulationConfig>(m, "SimulationConfig")
        .def(py::init<>())
        .def_readwrite("num_paths", &heston::SimulationConfig::num_paths)
        .def_readwrite("num_steps", &heston::SimulationConfig::num_steps)
        .def_readwrite("num_batches", &heston::SimulationConfig::num_batches)
        .def_readwrite("seed", &heston::SimulationConfig::seed)
        .def_readwrite("use_antithetic", &heston::SimulationConfig::use_antithetic)
        .def_readwrite("use_sobol", &heston::SimulationConfig::use_sobol);

    py::class_<heston::PriceResult>(m, "PriceResult")
        .def(py::init<>())
        .def_readonly("price", &heston::PriceResult::price)
        .def_readonly("std_error", &heston::PriceResult::std_error);

    py::class_<heston::GreekResult>(m, "GreekResult")
        .def(py::init<>())
        .def_readonly("delta", &heston::GreekResult::delta)
        .def_readonly("gamma", &heston::GreekResult::gamma)
        .def_readonly("vega", &heston::GreekResult::vega);

    py::class_<heston::AnalyticalConfig>(m, "AnalyticalConfig")
        .def(py::init<>())
        .def_readwrite("cos_terms", &heston::AnalyticalConfig::cos_terms)
        .def_readwrite("fft_power", &heston::AnalyticalConfig::fft_power)
        .def_readwrite("fft_eta", &heston::AnalyticalConfig::fft_eta)
        .def_readwrite("fft_alpha", &heston::AnalyticalConfig::fft_alpha);

    py::class_<heston::FFTResult>(m, "FFTResult")
        .def(py::init<>())
        .def_readonly("strikes", &heston::FFTResult::strikes)
        .def_readonly("prices", &heston::FFTResult::prices);

    m.def("price_option_qmc", &heston::price_option_qmc, "Price a European option under Heston QMC");
    m.def("has_cuda", &heston::has_cuda, "Whether this build includes CUDA acceleration");
#ifdef HESTON_HAS_CUDA
    m.def(
        "price_option_qmc_cuda",
        &heston::price_option_qmc_cuda,
        "Price a European option under Heston MC using CUDA",
        py::arg("option"),
        py::arg("model"),
        py::arg("num_paths"),
        py::arg("seed") = 42
    );
#endif
    m.def(
        "price_option_cos",
        &heston::price_option_cos,
        "Price a European option via COS characteristic-function expansion",
        py::arg("option"),
        py::arg("model"),
        py::arg("num_terms") = 160
    );
    m.def(
        "price_surface_carr_madan",
        &heston::price_surface_carr_madan,
        "Price a strike grid via Carr-Madan FFT",
        py::arg("spot"),
        py::arg("maturity"),
        py::arg("is_call"),
        py::arg("model"),
        py::arg("cfg") = heston::AnalyticalConfig{}
    );
    m.def("finite_difference_greeks", &heston::finite_difference_greeks, "Compute delta/gamma/vega via finite differences");
    m.def(
        "analytical_greeks_cos",
        &heston::analytical_greeks_cos,
        "Compute deterministic delta/gamma/vega from COS prices",
        py::arg("option"),
        py::arg("model"),
        py::arg("num_terms") = 160
    );
    m.def("bootstrap_cumulative_shocks", &heston::bootstrap_cumulative_shocks, "Bootstrap cumulative spot shocks from return samples");
}
