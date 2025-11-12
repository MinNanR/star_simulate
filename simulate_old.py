import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from pandas.core.interchange.dataframe_protocol import DataFrame

base_rate = {
    15: (0.3, 0.679, 0.021),
    16: (0.3, 0.679, 0.021),
    17: (0.3, 0.679, 0.021),
    18: (0.3, 0.672, 0.028),
    19: (0.3, 0.672, 0.028),
    20: (0.3, 0.63, 0.07),
    21: (0.3, 0.63, 0.07),
    22: (0.03, 0.776, 0.194)
}


# 保护修正
def protect_modify(rates):
    return {
        star: (p_succ, p_fail + p_des, 0) if star <= 16 else (p_succ, p_fail, p_des)
        for star, (p_succ, p_fail, p_des) in rates.items()
    }


# 抓星修正
def catch_modify(rates):
    return {
        star: (p_succ * 1.05, p_fail - p_succ * 0.05, p_des)
        for star, (p_succ, p_fail, p_des) in rates.items()
    }


# 必成修正
def event_succ_modify(rates):
    return {
        star: (1, 0, 0) if star == 15 else (p_succ, p_fail, p_des)
        for star, (p_succ, p_fail, p_des) in rates.items()
    }


def attempt_cost(star, equip_level):
    val = (equip_level ** 3) * ((star + 1) ** 2.7) / 2000 + 10
    return 100 * round(val)


def execute_simulate(target_star, apply_rates):
    fail_to = {
        15: 15, 16: 15, 17: 16, 18: 17,
        19: 18, 20: 20, 21: 20, 22: 21
    }
    success_rate = np.zeros(30)
    fail_rate = np.zeros(30)

    # base_rates = catch_modify(base_rate)
    # base_rates = protect_modify(base_rates)
    # base_rates = event_succ_modify(base_rates)

    for s, (a, b, c) in apply_rates.items():
        success_rate[s], fail_rate[s] = a, b

    batch_size = 10_000
    stars = np.full(batch_size, 15)
    destroy_count = np.zeros(batch_size, dtype=int)
    attempt_count = np.zeros(batch_size, dtype=int)
    # 上上次点星结果，是否掉星
    decrease_flag_1 = np.zeros(batch_size, dtype=bool)
    # 上次点星结果，是否掉星
    decrease_flag_2 = np.zeros(batch_size, dtype=bool)
    while np.any(stars < target_star):
        active_idx = stars < target_star
        active_stars = stars[active_idx]
        active_count = len(active_stars)
        r = np.random.default_rng().random(active_count)

        decrease_two_times_mask = decrease_flag_1[active_idx] & decrease_flag_2[active_idx]
        p_succ, p_fail = success_rate[active_stars], fail_rate[active_stars]

        # succ_mask = (r < p_succ) | decrease_two_times_mask
        # fail_mask = ((r >= p_succ) & (r < (p_succ + p_fail))) & ~succ_mask
        # destroy_mask = ~(succ_mask | fail_mask)
        succ_mask = r < p_succ
        fail_mask = (r >= p_succ) & (r < (p_succ + p_fail))
        destroy_mask = ~(succ_mask | fail_mask)
        # destroy_mask = r >= p_succ + p_fail

        active_stars[succ_mask] += 1
        active_stars[fail_mask] = np.array([fail_to[s] for s in active_stars[fail_mask]])
        active_stars[destroy_mask] = 15

        decrease_flag_1[active_idx] = decrease_flag_2[active_idx]
        decrease_flag_2[active_idx] = (active_stars < stars[active_idx]) & fail_mask

        stars[active_idx] = active_stars
        destroy_count[active_idx] += destroy_mask
        attempt_count[active_idx] += 1

    return pd.DataFrame({"attempt_count": attempt_count, "destroy_count": destroy_count})


if __name__ == '__main__':
    n_proc = os.cpu_count()

    rates = [catch_modify(base_rate), protect_modify(catch_modify(base_rate))]
    #没有保护

    for target_star in range(22,23):
        for rate_mode in range(len(rates)):
            with ProcessPoolExecutor(max_workers=n_proc) as executor:
                print(time.strftime('%Y-%m-%d %H:%M:%S'), " - mode =" , rate_mode)
                # futures = [executor.submit(simulate_narray, 29) for _ in range(10)]
                # results = [f.result() for f in futures]
                apply_rate = rates[rate_mode]
                futures = [executor.submit(execute_simulate, target_star, rates[rate_mode]) for _ in range(100)]
                results = [f.result() for f in futures]
                df = pd.concat(results, ignore_index=True)
                # df = pd.DataFrame(results, columns=['attempt_count', 'destroy_count'])
                print(target_star, rate_mode, df["destroy_count"].mean())
                print(target_star,rate_mode, df["destroy_count"].var())
                path = "result_old/{}-{}.csv".format(target_star, rate_mode)
                # df.to_csv(path, index=False)

                print(time.strftime('%Y-%m-%d %H:%M:%S'))
        # print(np.mean(results))
