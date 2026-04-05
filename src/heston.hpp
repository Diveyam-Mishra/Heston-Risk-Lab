#pragma once

#include <cstdint>
#include <vector>

namespace heston {

struct HestonParams {
    double kappa{2.0};
    double theta{0.04};
    double sigma{0.5};
    double rho{-0.7};
    double v0{0.04};
    double rate{0.02};
};

struct OptionParams {
    double spot{100.0};
    double strike{100.0};
    double maturity{0.5};
    bool is_call{true};
};

struct SimulationConfig {
    int num_paths{32768};
    int num_steps{64};
    int num_batches{8};
    std::uint64_t seed{42};
    bool use_antithetic{true};
    bool use_sobol{false};
};

struct PriceResult {
    double price{0.0};
    double std_error{0.0};
};

struct GreekResult {
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
};

struct AnalyticalConfig {
    int cos_terms{160};
    int fft_power{12};
    double fft_eta{0.25};
    double fft_alpha{1.5};
};

struct FFTResult {
    std::vector<double> strikes;
    std::vector<double> prices;
};

PriceResult price_option_qmc(
    const OptionParams& option,
    const HestonParams& model,
    const SimulationConfig& cfg
);

PriceResult price_option_qmc_cuda(
    const OptionParams& option,
    const HestonParams& model,
    int num_paths,
    std::uint64_t seed
);

bool has_cuda();

GreekResult finite_difference_greeks(
    const OptionParams& option,
    const HestonParams& model,
    const SimulationConfig& cfg,
    double relative_spot_bump = 0.01,
    double variance_bump = 0.01
);

std::vector<double> bootstrap_cumulative_shocks(
    const std::vector<double>& returns,
    int horizon_days,
    int scenarios,
    std::uint64_t seed
);

double price_option_cos(
    const OptionParams& option,
    const HestonParams& model,
    int num_terms = 160
);

FFTResult price_surface_carr_madan(
    double spot,
    double maturity,
    bool is_call,
    const HestonParams& model,
    const AnalyticalConfig& cfg = {}
);

GreekResult analytical_greeks_cos(
    const OptionParams& option,
    const HestonParams& model,
    int num_terms = 160
);

}  // namespace heston
