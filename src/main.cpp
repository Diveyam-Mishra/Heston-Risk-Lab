#include "heston.hpp"

#include <iomanip>
#include <iostream>

int main() {
    heston::OptionParams option;
    option.spot = 100.0;
    option.strike = 100.0;
    option.maturity = 30.0 / 252.0;
    option.is_call = true;

    heston::HestonParams model;
    model.kappa = 2.1;
    model.theta = 0.04;
    model.sigma = 0.55;
    model.rho = -0.72;
    model.v0 = 0.05;
    model.rate = 0.015;

    heston::SimulationConfig cfg;
    cfg.num_paths = 50000;
    cfg.num_steps = 64;
    cfg.num_batches = 10;

    const auto px = heston::price_option_qmc(option, model, cfg);
    const auto gr = heston::finite_difference_greeks(option, model, cfg, 0.01, 0.05);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Heston-QMC Price: " << px.price << "  (stderr=" << px.std_error << ")\n";
    std::cout << "Delta: " << gr.delta << "\n";
    std::cout << "Gamma: " << gr.gamma << "\n";
    std::cout << "Vega : " << gr.vega << "\n";

    return 0;
}
