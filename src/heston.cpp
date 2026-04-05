#include "heston.hpp"
#include "joe_kuo_directions.hpp"

#include <algorithm>
#include <complex>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace heston {
namespace {

constexpr double kPi = 3.14159265358979323846;

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double black_scholes_price(
    double spot,
    double strike,
    double maturity,
    double rate,
    double sigma,
    bool is_call
) {
    if (maturity <= 0.0) {
        return is_call ? std::max(spot - strike, 0.0) : std::max(strike - spot, 0.0);
    }
    const double sqrt_t = std::sqrt(maturity);
    const double vol_t = std::max(1e-12, sigma) * sqrt_t;
    const double d1 = (std::log(std::max(1e-12, spot) / std::max(1e-12, strike)) + (rate + 0.5 * sigma * sigma) * maturity) /
                      vol_t;
    const double d2 = d1 - vol_t;
    if (is_call) {
        return spot * normal_cdf(d1) - strike * std::exp(-rate * maturity) * normal_cdf(d2);
    }
    return strike * std::exp(-rate * maturity) * normal_cdf(-d2) - spot * normal_cdf(-d1);
}

std::complex<double> heston_cf_log_spot(
    const std::complex<double>& u,
    double maturity,
    double spot,
    const HestonParams& model
) {
    // Heston characteristic function in log-spot form.
    // We use the "little Heston trap" branch switch (|g|<=1) for numerical stability
    // of the log term when maturity is long or vol-of-vol is elevated.
    const std::complex<double> i(0.0, 1.0);
    const double kappa = std::max(1e-8, model.kappa);
    const double theta = std::max(1e-12, model.theta);
    const double sigma = std::max(1e-8, model.sigma);
    const double rho = std::max(-0.999, std::min(0.999, model.rho));
    const double v0 = std::max(1e-12, model.v0);

    const std::complex<double> b = kappa - rho * sigma * i * u;
    std::complex<double> d = std::sqrt(b * b + sigma * sigma * (u * u + i * u));
    std::complex<double> g = (b - d) / (b + d);

    if (std::abs(g) > 1.0) {
        g = 1.0 / g;
        d = -d;
    }

    const std::complex<double> exp_minus_dt = std::exp(-d * maturity);
    const std::complex<double> one_minus_g_exp = 1.0 - g * exp_minus_dt;
    const std::complex<double> one_minus_g = 1.0 - g;

    const std::complex<double> c = i * u * (std::log(std::max(1e-12, spot)) + model.rate * maturity) +
                                   (kappa * theta / (sigma * sigma)) *
                                       ((b - d) * maturity - 2.0 * std::log(one_minus_g_exp / one_minus_g));
    const std::complex<double> d_coeff = ((b - d) / (sigma * sigma)) * ((1.0 - exp_minus_dt) / one_minus_g_exp);
    return std::exp(c + d_coeff * v0);
}

double truncation_mean_log_moneyness(const OptionParams& option, const HestonParams& model) {
    const double t = std::max(1e-8, option.maturity);
    const double kappa = std::max(1e-8, model.kappa);
    const double x0 = std::log(std::max(1e-12, option.spot) / std::max(1e-12, option.strike));
    const double drift = model.rate * t;
    const double mean_var = model.theta * t + (model.v0 - model.theta) * (1.0 - std::exp(-kappa * t)) / kappa;
    return x0 + drift - 0.5 * std::max(1e-10, mean_var);
}

double truncation_var_proxy(const OptionParams& option, const HestonParams& model) {
    const double t = std::max(1e-8, option.maturity);
    const double kappa = std::max(1e-8, model.kappa);
    const double mean_var = model.theta * t + (model.v0 - model.theta) * (1.0 - std::exp(-kappa * t)) / kappa;
    const double vol_of_vol_term = 0.25 * model.sigma * model.sigma * t * t;
    return std::max(1e-10, std::abs(mean_var) + vol_of_vol_term);
}

double cos_chi_k(int k, double a, double b, double c, double d) {
    const double omega = static_cast<double>(k) * kPi / (b - a);
    const double dm = d - a;
    const double cm = c - a;
    const double exp_d = std::exp(d);
    const double exp_c = std::exp(c);
    const double cos_d = std::cos(omega * dm);
    const double cos_c = std::cos(omega * cm);
    const double sin_d = std::sin(omega * dm);
    const double sin_c = std::sin(omega * cm);
    return (exp_d * (cos_d + omega * sin_d) - exp_c * (cos_c + omega * sin_c)) / (1.0 + omega * omega);
}

double cos_psi_k(int k, double a, double b, double c, double d) {
    const double omega = static_cast<double>(k) * kPi / (b - a);
    if (k == 0) {
        return d - c;
    }
    const double dm = d - a;
    const double cm = c - a;
    return (std::sin(omega * dm) - std::sin(omega * cm)) / omega;
}

double cos_call_price_core(const OptionParams& option, const HestonParams& model, int num_terms) {
    const int n = std::max(16, num_terms);
    const double t = std::max(1e-8, option.maturity);
    const double strike = std::max(1e-12, option.strike);
    const double mean = truncation_mean_log_moneyness(option, model);
    const double var_proxy = truncation_var_proxy(option, model);
    // COS truncation interval: [c1 - L*sqrt(c2), c1 + L*sqrt(c2)] with L=12.
    // This conservative width improves tail capture for stressed Heston regimes.
    const double width = 12.0 * std::sqrt(var_proxy);
    const double a = mean - width;
    const double b = mean + width;

    if (b <= 0.0) {
        return 0.0;
    }

    const std::complex<double> i(0.0, 1.0);
    double sum = 0.0;
    for (int k = 0; k < n; ++k) {
        const double u = static_cast<double>(k) * kPi / (b - a);
        const std::complex<double> phi =
            std::exp(-i * u * std::log(strike)) * heston_cf_log_spot(std::complex<double>(u, 0.0), t, option.spot, model);
        const std::complex<double> phase = std::exp(-i * u * a);
        const double vk = 2.0 / (b - a) * (cos_chi_k(k, a, b, 0.0, b) - cos_psi_k(k, a, b, 0.0, b));
        const double weight = (k == 0) ? 0.5 : 1.0;
        sum += weight * std::real(phi * phase) * vk;
    }

    return strike * std::exp(-model.rate * t) * sum;
}

void fft_in_place(std::vector<std::complex<double>>& data) {
    const std::size_t n = data.size();
    std::size_t j = 0;
    for (std::size_t i = 1; i < n; ++i) {
        std::size_t bit = n >> 1;
        while ((j & bit) != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }

    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t k = 0; k < len / 2; ++k) {
                const auto u = data[i + k];
                const auto v = data[i + k + len / 2] * w;
                data[i + k] = u + v;
                data[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

class Halton {
public:
    Halton() : index_(1) {}

    double next(int dim, double shift) {
        static const int primes[] = {
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
            59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113
        };
        const int base = primes[dim % (sizeof(primes) / sizeof(primes[0]))];
        double f = 1.0;
        double r = 0.0;
        std::uint64_t i = index_;
        while (i > 0) {
            f /= static_cast<double>(base);
            r += f * static_cast<double>(i % base);
            i /= base;
        }
        r += shift;
        r -= std::floor(r);
        return std::min(std::max(r, 1e-12), 1.0 - 1e-12);
    }

    void advance() { ++index_; }

private:
    std::uint64_t index_;
};

class Sobol {
public:
    explicit Sobol(int dimensions) : dimensions_(dimensions), index_(0) {
        if (dimensions_ <= 0 || dimensions_ > sobol_data::kSobolSupportedDims) {
            throw std::invalid_argument("Sobol dimensions must be in [1, 128]");
        }
        directions_.assign(static_cast<std::size_t>(dimensions_ * sobol_data::kSobolDirectionBits), 0U);
        state_.assign(static_cast<std::size_t>(dimensions_), 0U);
        shift_.assign(static_cast<std::size_t>(dimensions_), 0U);
        initialize_direction_numbers();
    }

    void set_digital_shift(std::mt19937_64& rng) {
        std::uniform_int_distribution<std::uint32_t> unif(0U, 0xFFFFFFFFU);
        for (int dim = 0; dim < dimensions_; ++dim) {
            shift_[static_cast<std::size_t>(dim)] = unif(rng);
        }
    }

    void next(std::vector<double>& point) {
        if (point.size() != static_cast<std::size_t>(dimensions_)) {
            point.assign(static_cast<std::size_t>(dimensions_), 0.0);
        }

        std::uint64_t v = index_ + 1ULL;
        int c = 0;
        while ((v & 1ULL) == 0ULL && c < sobol_data::kSobolDirectionBits - 1) {
            ++c;
            v >>= 1ULL;
        }

        constexpr double kScale = 1.0 / 4294967296.0;
        for (int dim = 0; dim < dimensions_; ++dim) {
            const std::size_t offset = static_cast<std::size_t>(dim * sobol_data::kSobolDirectionBits + c);
            state_[static_cast<std::size_t>(dim)] ^= directions_[offset];
            const std::uint32_t scrambled = state_[static_cast<std::size_t>(dim)] ^ shift_[static_cast<std::size_t>(dim)];
            point[static_cast<std::size_t>(dim)] = (static_cast<double>(scrambled) + 0.5) * kScale;
        }
        ++index_;
    }

private:
    void initialize_direction_numbers() {
        for (int bit = 0; bit < sobol_data::kSobolDirectionBits; ++bit) {
            directions_[static_cast<std::size_t>(bit)] = (1U << (31 - bit));
        }

        for (int dim = 1; dim < dimensions_; ++dim) {
            const auto& row = sobol_data::kJoeKuoFirst127[static_cast<std::size_t>(dim - 1)];
            const int s = row.s;
            const std::uint32_t a = row.a;

            std::vector<std::uint32_t> v(static_cast<std::size_t>(sobol_data::kSobolDirectionBits), 0U);
            for (int i = 0; i < s; ++i) {
                v[static_cast<std::size_t>(i)] = row.m[static_cast<std::size_t>(i)] << (31 - i);
            }

            for (int i = s; i < sobol_data::kSobolDirectionBits; ++i) {
                std::uint32_t value = v[static_cast<std::size_t>(i - s)] ^ (v[static_cast<std::size_t>(i - s)] >> s);
                for (int k = 1; k <= s - 1; ++k) {
                    const std::uint32_t ak = (a >> (s - 1 - k)) & 1U;
                    if (ak != 0U) {
                        value ^= v[static_cast<std::size_t>(i - k)];
                    }
                }
                v[static_cast<std::size_t>(i)] = value;
            }

            for (int bit = 0; bit < sobol_data::kSobolDirectionBits; ++bit) {
                directions_[static_cast<std::size_t>(dim * sobol_data::kSobolDirectionBits + bit)] =
                    v[static_cast<std::size_t>(bit)];
            }
        }
    }

    int dimensions_;
    std::uint64_t index_;
    std::vector<std::uint32_t> directions_;
    std::vector<std::uint32_t> state_;
    std::vector<std::uint32_t> shift_;
};

double inv_norm_cdf(double p) {
    static const double a1 = -3.969683028665376e+01;
    static const double a2 = 2.209460984245205e+02;
    static const double a3 = -2.759285104469687e+02;
    static const double a4 = 1.383577518672690e+02;
    static const double a5 = -3.066479806614716e+01;
    static const double a6 = 2.506628277459239e+00;

    static const double b1 = -5.447609879822406e+01;
    static const double b2 = 1.615858368580409e+02;
    static const double b3 = -1.556989798598866e+02;
    static const double b4 = 6.680131188771972e+01;
    static const double b5 = -1.328068155288572e+01;

    static const double c1 = -7.784894002430293e-03;
    static const double c2 = -3.223964580411365e-01;
    static const double c3 = -2.400758277161838e+00;
    static const double c4 = -2.549732539343734e+00;
    static const double c5 = 4.374664141464968e+00;
    static const double c6 = 2.938163982698783e+00;

    static const double d1 = 7.784695709041462e-03;
    static const double d2 = 3.224671290700398e-01;
    static const double d3 = 2.445134137142996e+00;
    static const double d4 = 3.754408661907416e+00;

    static const double p_low = 0.02425;
    static const double p_high = 1.0 - p_low;

    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

double simulate_payoff_halton(
    const OptionParams& option,
    const HestonParams& model,
    int num_steps,
    Halton& halton,
    double shift1,
    double shift2,
    bool antithetic
) {
    const double dt = option.maturity / static_cast<double>(num_steps);
    std::vector<double> uniforms(static_cast<std::size_t>(2 * num_steps), 0.0);
    for (int step = 0; step < num_steps; ++step) {
        uniforms[static_cast<std::size_t>(2 * step)] = halton.next(2 * step, shift1);
        uniforms[static_cast<std::size_t>(2 * step + 1)] = halton.next(2 * step + 1, shift2);
    }

    auto one_path = [&](double sign) {
        double spot = option.spot;
        double variance = std::max(1e-12, model.v0);

        for (int step = 0; step < num_steps; ++step) {
            const double u1 = uniforms[static_cast<std::size_t>(2 * step)];
            const double u2 = uniforms[static_cast<std::size_t>(2 * step + 1)];
            const double z1 = sign * inv_norm_cdf(u1);
            const double zi = sign * inv_norm_cdf(u2);
            const double z2 = model.rho * z1 + std::sqrt(std::max(0.0, 1.0 - model.rho * model.rho)) * zi;

            const double var_sqrt_dt = std::sqrt(std::max(variance, 0.0) * dt);
            variance = std::max(
                variance + model.kappa * (model.theta - variance) * dt + model.sigma * var_sqrt_dt * z2,
                0.0
            );

            const double drift = (model.rate - 0.5 * std::max(variance, 0.0)) * dt;
            const double diffusion = std::sqrt(std::max(variance, 0.0) * dt) * z1;
            spot *= std::exp(drift + diffusion);
        }

        if (option.is_call) {
            return std::max(spot - option.strike, 0.0);
        }
        return std::max(option.strike - spot, 0.0);
    };

    const double payoff = one_path(1.0);
    if (!antithetic) {
        return payoff;
    }
    return 0.5 * (payoff + one_path(-1.0));
}

double simulate_payoff_sobol(
    const OptionParams& option,
    const HestonParams& model,
    int num_steps,
    Sobol& sobol,
    bool antithetic
) {
    const double dt = option.maturity / static_cast<double>(num_steps);
    std::vector<double> point;
    sobol.next(point);

    auto one_path = [&](double sign) {
        double spot = option.spot;
        double variance = std::max(1e-12, model.v0);

        for (int step = 0; step < num_steps; ++step) {
            const double u1 = point[static_cast<std::size_t>(2 * step)];
            const double u2 = point[static_cast<std::size_t>(2 * step + 1)];
            const double z1 = sign * inv_norm_cdf(u1);
            const double zi = sign * inv_norm_cdf(u2);
            const double z2 = model.rho * z1 + std::sqrt(std::max(0.0, 1.0 - model.rho * model.rho)) * zi;

            const double var_sqrt_dt = std::sqrt(std::max(variance, 0.0) * dt);
            variance = std::max(
                variance + model.kappa * (model.theta - variance) * dt + model.sigma * var_sqrt_dt * z2,
                0.0
            );

            const double drift = (model.rate - 0.5 * std::max(variance, 0.0)) * dt;
            const double diffusion = std::sqrt(std::max(variance, 0.0) * dt) * z1;
            spot *= std::exp(drift + diffusion);
        }

        if (option.is_call) {
            return std::max(spot - option.strike, 0.0);
        }
        return std::max(option.strike - spot, 0.0);
    };

    const double payoff = one_path(1.0);
    if (!antithetic) {
        return payoff;
    }
    return 0.5 * (payoff + one_path(-1.0));
}

}  // namespace

PriceResult price_option_qmc(const OptionParams& option, const HestonParams& model, const SimulationConfig& cfg) {
    if (cfg.num_paths <= 0 || cfg.num_steps <= 0 || cfg.num_batches <= 0) {
        throw std::invalid_argument("SimulationConfig values must be positive");
    }

    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::vector<double> shift1(static_cast<std::size_t>(cfg.num_batches));
    std::vector<double> shift2(static_cast<std::size_t>(cfg.num_batches));
    std::vector<std::uint64_t> batch_seeds(static_cast<std::size_t>(cfg.num_batches));
    for (int batch = 0; batch < cfg.num_batches; ++batch) {
        shift1[static_cast<std::size_t>(batch)] = unif(rng);
        shift2[static_cast<std::size_t>(batch)] = unif(rng);
        batch_seeds[static_cast<std::size_t>(batch)] = splitmix64(cfg.seed + static_cast<std::uint64_t>(batch));
    }

    std::vector<double> batch_estimates(static_cast<std::size_t>(cfg.num_batches), 0.0);

    const int paths_per_batch = std::max(1, cfg.num_paths / cfg.num_batches);

    #pragma omp parallel for
    for (int batch = 0; batch < cfg.num_batches; ++batch) {
        const double local_shift1 = shift1[static_cast<std::size_t>(batch)];
        const double local_shift2 = shift2[static_cast<std::size_t>(batch)];
        const std::uint64_t local_seed = batch_seeds[static_cast<std::size_t>(batch)];

        double sum = 0.0;
        if (cfg.use_sobol) {
            Sobol sobol(2 * cfg.num_steps);
            std::mt19937_64 local_rng(local_seed);
            sobol.set_digital_shift(local_rng);

            for (int p = 0; p < paths_per_batch; ++p) {
                sum += simulate_payoff_sobol(option, model, cfg.num_steps, sobol, cfg.use_antithetic);
            }
        } else {
            Halton halton;
            for (int p = 0; p < paths_per_batch; ++p) {
                sum += simulate_payoff_halton(
                    option,
                    model,
                    cfg.num_steps,
                    halton,
                    local_shift1,
                    local_shift2,
                    cfg.use_antithetic
                );
                halton.advance();
            }
        }

        const double discount = std::exp(-model.rate * option.maturity);
        batch_estimates[static_cast<std::size_t>(batch)] = discount * (sum / static_cast<double>(paths_per_batch));
    }

    const double mean = std::accumulate(batch_estimates.begin(), batch_estimates.end(), 0.0) /
                        static_cast<double>(batch_estimates.size());

    double variance = 0.0;
    for (double x : batch_estimates) {
        const double d = x - mean;
        variance += d * d;
    }
    variance /= static_cast<double>(std::max(1, cfg.num_batches - 1));

    PriceResult result;
    result.price = mean;
    result.std_error = std::sqrt(variance / static_cast<double>(cfg.num_batches));
    return result;
}

#ifndef HESTON_HAS_CUDA
PriceResult price_option_qmc_cuda(
    const OptionParams&,
    const HestonParams&,
    int,
    std::uint64_t
) {
    throw std::runtime_error("CUDA pricing requested but this build does not include CUDA support");
}
#endif

bool has_cuda() {
#ifdef HESTON_HAS_CUDA
    return true;
#else
    return false;
#endif
}

GreekResult finite_difference_greeks(
    const OptionParams& option,
    const HestonParams& model,
    const SimulationConfig& cfg,
    double relative_spot_bump,
    double variance_bump
) {
    const double ds = std::max(1e-6, option.spot * relative_spot_bump);

    OptionParams up = option;
    OptionParams down = option;
    up.spot = option.spot + ds;
    down.spot = std::max(1e-8, option.spot - ds);

    const auto p0 = price_option_qmc(option, model, cfg).price;
    const auto pup = price_option_qmc(up, model, cfg).price;
    const auto pdown = price_option_qmc(down, model, cfg).price;

    HestonParams v_up = model;
    HestonParams v_down = model;
    v_up.v0 = model.v0 * (1.0 + variance_bump);
    v_down.v0 = std::max(1e-8, model.v0 * (1.0 - variance_bump));

    const auto pvega_up = price_option_qmc(option, v_up, cfg).price;
    const auto pvega_down = price_option_qmc(option, v_down, cfg).price;

    GreekResult g;
    g.delta = (pup - pdown) / (up.spot - down.spot);
    g.gamma = (pup - 2.0 * p0 + pdown) / (ds * ds);
    g.vega = (pvega_up - pvega_down) / (v_up.v0 - v_down.v0);
    return g;
}

std::vector<double> bootstrap_cumulative_shocks(
    const std::vector<double>& returns,
    int horizon_days,
    int scenarios,
    std::uint64_t seed
) {
    if (returns.empty()) {
        throw std::invalid_argument("Returns vector is empty");
    }
    if (horizon_days <= 0 || scenarios <= 0) {
        throw std::invalid_argument("horizon_days and scenarios must be positive");
    }

    std::vector<double> shocks(static_cast<std::size_t>(scenarios), 0.0);

    #pragma omp parallel for
    for (int s = 0; s < scenarios; ++s) {
        std::mt19937_64 rng(splitmix64(seed + static_cast<std::uint64_t>(s) * 0x9e3779b97f4a7c15ULL));
        std::uniform_int_distribution<std::size_t> pick(0, returns.size() - 1);
        double log_growth = 0.0;
        for (int h = 0; h < horizon_days; ++h) {
            const double r = returns[pick(rng)];
            const double clipped = std::max(-0.95, r);
            log_growth += std::log1p(clipped);
        }
        shocks[static_cast<std::size_t>(s)] = std::exp(log_growth);
    }

    return shocks;
}

double price_option_cos(const OptionParams& option, const HestonParams& model, int num_terms) {
    if (option.maturity <= 0.0) {
        return option.is_call ? std::max(option.spot - option.strike, 0.0) : std::max(option.strike - option.spot, 0.0);
    }
    if (model.sigma <= 1e-8) {
        const double sigma_bs = std::sqrt(std::max(1e-12, model.v0));
        return black_scholes_price(option.spot, option.strike, option.maturity, model.rate, sigma_bs, option.is_call);
    }

    const double call_price = std::max(0.0, cos_call_price_core(option, model, num_terms));
    if (option.is_call) {
        return std::min(option.spot, call_price);
    }

    const double discounted_strike = option.strike * std::exp(-model.rate * option.maturity);
    const double put_price = call_price - option.spot + discounted_strike;
    return std::max(0.0, std::min(discounted_strike, put_price));
}

FFTResult price_surface_carr_madan(
    double spot,
    double maturity,
    bool is_call,
    const HestonParams& model,
    const AnalyticalConfig& cfg
) {
    const int fft_power = std::max(8, cfg.fft_power);
    const std::size_t n = static_cast<std::size_t>(1) << fft_power;
    const double eta = std::max(1e-4, cfg.fft_eta);
    const double alpha = std::max(0.25, cfg.fft_alpha);
    const double lambda = 2.0 * kPi / (static_cast<double>(n) * eta);
    const double b = 0.5 * static_cast<double>(n) * lambda;

    std::vector<std::complex<double>> grid(n);
    const std::complex<double> i(0.0, 1.0);

    // Carr-Madan damping alpha enforces integrability of the call payoff transform.
    for (std::size_t j = 0; j < n; ++j) {
        const double v = static_cast<double>(j) * eta;
        const std::complex<double> u(v, -(alpha + 1.0));
        const std::complex<double> phi = heston_cf_log_spot(u, std::max(1e-8, maturity), std::max(1e-12, spot), model);
        const std::complex<double> denom =
            (alpha * alpha + alpha - v * v) + i * ((2.0 * alpha + 1.0) * v);
        const std::complex<double> psi = std::exp(-model.rate * std::max(1e-8, maturity)) * phi / denom;

        const double simpson = (j == 0) ? 1.0 : ((j % 2 == 0) ? 2.0 : 4.0);
        const std::complex<double> phase = std::exp(i * v * b);
        grid[j] = phase * psi * (eta * simpson / 3.0);
    }

    fft_in_place(grid);

    FFTResult out;
    out.strikes.reserve(n);
    out.prices.reserve(n);

    for (std::size_t m = 0; m < n; ++m) {
        const double log_strike = -b + static_cast<double>(m) * lambda;
        const double strike = std::exp(log_strike);
        double call_price = std::exp(-alpha * log_strike) * std::real(grid[m]) / kPi;
        call_price = std::max(0.0, std::min(std::max(1e-12, spot), call_price));

        double price = call_price;
        if (!is_call) {
            const double discounted_strike = strike * std::exp(-model.rate * std::max(1e-8, maturity));
            price = std::max(0.0, call_price - spot + discounted_strike);
        }

        out.strikes.push_back(strike);
        out.prices.push_back(price);
    }

    return out;
}

GreekResult analytical_greeks_cos(const OptionParams& option, const HestonParams& model, int num_terms) {
    const double ds = std::max(1e-4, 0.01 * std::max(1e-8, option.spot));
    const double dv = std::max(1e-5, 0.01 * std::max(1e-8, model.v0));

    OptionParams up = option;
    OptionParams down = option;
    up.spot = option.spot + ds;
    down.spot = std::max(1e-8, option.spot - ds);

    const double p0 = price_option_cos(option, model, num_terms);
    const double pup = price_option_cos(up, model, num_terms);
    const double pdown = price_option_cos(down, model, num_terms);

    HestonParams vup = model;
    HestonParams vdown = model;
    vup.v0 = model.v0 + dv;
    vdown.v0 = std::max(1e-8, model.v0 - dv);
    const double pvega_up = price_option_cos(option, vup, num_terms);
    const double pvega_down = price_option_cos(option, vdown, num_terms);

    GreekResult g;
    g.delta = (pup - pdown) / (up.spot - down.spot);
    g.gamma = (pup - 2.0 * p0 + pdown) / (ds * ds);
    g.vega = (pvega_up - pvega_down) / (vup.v0 - vdown.v0);
    return g;
}

}  // namespace heston
