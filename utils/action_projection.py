import torch


def project_action(raw_action, states, env):
    """
    raw_action: [B, 6]，前 4 维 DG(kW)，后 2 维 ESS 抽象动作 [-1, 1]
    states:     [B, 6]，归一化状态 [load, pv, wind, soc1, soc2, price]
    返回:       [B, 6]，前 4 维 DG(kW)，后 2 维 ESS 实际功率(kW)
    """
    obs_min = torch.as_tensor(env.obs_min, dtype=raw_action.dtype, device=raw_action.device)
    obs_max = torch.as_tensor(env.obs_max, dtype=raw_action.dtype, device=raw_action.device)

    soc = obs_min[3:5] + states[:, 3:5] * (obs_max[3:5] - obs_min[3:5])
    soc_1, soc_2 = soc[:, 0], soc[:, 1]

    up_1 = (env.max_soc_1 - soc_1) * env.capacity_1 / env.ita_charge_1
    low_1 = (env.min_soc_1 - soc_1) * env.capacity_1 * env.ita_discharge_1
    up_2 = (env.max_soc_2 - soc_2) * env.capacity_2 / env.ita_charge_2
    low_2 = (env.min_soc_2 - soc_2) * env.capacity_2 * env.ita_discharge_2

    ess_1 = raw_action[:, 4]
    ess_2 = raw_action[:, 5]
    p_ess_1 = low_1 + (ess_1 + 1.0) / 2.0 * (up_1 - low_1)
    p_ess_2 = low_2 + (ess_2 + 1.0) / 2.0 * (up_2 - low_2)

    return torch.cat([
        raw_action[:, :4],
        p_ess_1.unsqueeze(1),
        p_ess_2.unsqueeze(1),
    ], dim=1)
