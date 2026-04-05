from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HigherGreekResult:
    delta: float
    gamma: float
    vega: float
    vanna: float
    volga: float
    charm: float


def _clone_option(option):
    obj = type(option)()
    obj.spot = option.spot
    obj.strike = option.strike
    obj.maturity = option.maturity
    obj.is_call = option.is_call
    return obj


def _clone_model(model):
    obj = type(model)()
    obj.kappa = model.kappa
    obj.theta = model.theta
    obj.sigma = model.sigma
    obj.rho = model.rho
    obj.v0 = model.v0
    obj.rate = model.rate
    return obj


def _price(heston_qmc, option, model, cfg, spot: float | None = None, v0: float | None = None, maturity: float | None = None) -> float:
    opt = _clone_option(option)
    mdl = _clone_model(model)
    if spot is not None:
        opt.spot = float(spot)
    if maturity is not None:
        opt.maturity = float(maturity)
    if v0 is not None:
        mdl.v0 = float(v0)
    return float(heston_qmc.price_option_qmc(opt, mdl, cfg).price)


def compute_higher_order_greeks(
    heston_qmc,
    option,
    model,
    cfg,
    relative_spot_bump: float = 0.01,
    variance_bump: float = 0.05,
    time_bump_days: int = 1,
) -> HigherGreekResult:
    s0 = float(option.spot)
    v0 = float(model.v0)
    t0 = float(option.maturity)

    ds = max(1e-6, s0 * relative_spot_bump)
    dv = max(1e-6, v0 * variance_bump)
    dt = max(1e-6, time_bump_days / 252.0)

    s_up = s0 + ds
    s_down = max(1e-8, s0 - ds)
    v_up = v0 + dv
    v_down = max(1e-8, v0 - dv)

    p0 = _price(heston_qmc, option, model, cfg)
    p_s_up = _price(heston_qmc, option, model, cfg, spot=s_up)
    p_s_down = _price(heston_qmc, option, model, cfg, spot=s_down)
    p_v_up = _price(heston_qmc, option, model, cfg, v0=v_up)
    p_v_down = _price(heston_qmc, option, model, cfg, v0=v_down)

    p_s_up_v_up = _price(heston_qmc, option, model, cfg, spot=s_up, v0=v_up)
    p_s_up_v_down = _price(heston_qmc, option, model, cfg, spot=s_up, v0=v_down)
    p_s_down_v_up = _price(heston_qmc, option, model, cfg, spot=s_down, v0=v_up)
    p_s_down_v_down = _price(heston_qmc, option, model, cfg, spot=s_down, v0=v_down)

    delta = (p_s_up - p_s_down) / (s_up - s_down)
    gamma = (p_s_up - 2.0 * p0 + p_s_down) / (ds * ds)
    vega = (p_v_up - p_v_down) / (v_up - v_down)

    vanna = (p_s_up_v_up - p_s_up_v_down - p_s_down_v_up + p_s_down_v_down) / (4.0 * ds * dv)
    volga = (p_v_up - 2.0 * p0 + p_v_down) / (dv * dv)

    t_up = max(1e-6, t0 + dt)
    t_down = max(1e-6, t0 - dt)
    p_s_up_t_up = _price(heston_qmc, option, model, cfg, spot=s_up, maturity=t_up)
    p_s_down_t_up = _price(heston_qmc, option, model, cfg, spot=s_down, maturity=t_up)
    p_s_up_t_down = _price(heston_qmc, option, model, cfg, spot=s_up, maturity=t_down)
    p_s_down_t_down = _price(heston_qmc, option, model, cfg, spot=s_down, maturity=t_down)

    delta_t_up = (p_s_up_t_up - p_s_down_t_up) / (s_up - s_down)
    delta_t_down = (p_s_up_t_down - p_s_down_t_down) / (s_up - s_down)
    charm = (delta_t_up - delta_t_down) / (t_up - t_down)

    return HigherGreekResult(
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        vanna=float(vanna),
        volga=float(volga),
        charm=float(charm),
    )
