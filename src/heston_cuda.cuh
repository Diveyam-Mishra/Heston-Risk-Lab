#pragma once

#include "heston.hpp"

namespace heston {

PriceResult price_option_qmc_cuda(
    const OptionParams& option,
    const HestonParams& model,
    int num_paths,
    std::uint64_t seed
);

}  // namespace heston
