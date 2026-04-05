#include "heston_cuda.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace heston {
namespace {

__global__ void heston_mc_kernel(
    double spot,
    double strike,
    double maturity,
    double kappa,
    double theta,
    double sigma,
    double rho,
    double v0,
    double rate,
    int num_steps,
    bool is_call,
    unsigned long long seed,
    double* payoffs,
    int num_paths
) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_paths) {
        return;
    }

    curandStatePhilox4_32_10_t state;
    curand_init(seed, static_cast<unsigned long long>(tid), 0ULL, &state);

    double s = spot;
    double v = fmax(1e-12, v0);
    const double dt = maturity / static_cast<double>(num_steps);

    for (int step = 0; step < num_steps; ++step) {
        const double z1 = curand_normal_double(&state);
        const double zi = curand_normal_double(&state);
        const double z2 = rho * z1 + sqrt(fmax(0.0, 1.0 - rho * rho)) * zi;

        const double var_sqrt_dt = sqrt(fmax(v, 0.0) * dt);
        v = fmax(v + kappa * (theta - v) * dt + sigma * var_sqrt_dt * z2, 0.0);

        const double drift = (rate - 0.5 * fmax(v, 0.0)) * dt;
        const double diffusion = sqrt(fmax(v, 0.0) * dt) * z1;
        s *= exp(drift + diffusion);
    }

    payoffs[tid] = is_call ? fmax(s - strike, 0.0) : fmax(strike - s, 0.0);
}

}  // namespace

PriceResult price_option_qmc_cuda(
    const OptionParams& option,
    const HestonParams& model,
    int num_paths,
    std::uint64_t seed
) {
    if (num_paths <= 0) {
        throw std::invalid_argument("num_paths must be positive");
    }

    double* d_payoffs = nullptr;
    cudaMalloc(&d_payoffs, sizeof(double) * static_cast<std::size_t>(num_paths));

    const int block_size = 256;
    const int grid_size = (num_paths + block_size - 1) / block_size;

    heston_mc_kernel<<<grid_size, block_size>>>(
        option.spot,
        option.strike,
        option.maturity,
        model.kappa,
        model.theta,
        model.sigma,
        model.rho,
        model.v0,
        model.rate,
        64,
        option.is_call,
        static_cast<unsigned long long>(seed),
        d_payoffs,
        num_paths
    );

    std::vector<double> h_payoffs(static_cast<std::size_t>(num_paths), 0.0);
    cudaMemcpy(
        h_payoffs.data(),
        d_payoffs,
        sizeof(double) * static_cast<std::size_t>(num_paths),
        cudaMemcpyDeviceToHost
    );
    cudaFree(d_payoffs);

    double sum = 0.0;
    for (double x : h_payoffs) {
        sum += x;
    }

    const double discount = std::exp(-model.rate * option.maturity);
    const double mean = discount * (sum / static_cast<double>(num_paths));

    double var = 0.0;
    for (double x : h_payoffs) {
        const double dx = discount * x - mean;
        var += dx * dx;
    }
    var /= static_cast<double>(std::max(1, num_paths - 1));

    PriceResult out;
    out.price = mean;
    out.std_error = std::sqrt(var / static_cast<double>(num_paths));
    return out;
}

}  // namespace heston
