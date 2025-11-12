import datetime
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

# -------------------------------
# 强化参数定义（成功/失败/毁坏率）
# -------------------------------
base_rates = {
    12: (0.4, 0.6, 0),
    13: (0.35, 0.65, 0),
    14: (0.3, 0.7, 0),
    15: (0.30, 0.679, 0.021),
    16: (0.30, 0.679, 0.021),
    17: (0.15, 0.782, 0.068),
    18: (0.15, 0.782, 0.068),
    19: (0.15, 0.765, 0.085),
    20: (0.30, 0.595, 0.105),
    21: (0.15, 0.7225, 0.1275),
    22: (0.15, 0.68, 0.17),
    23: (0.10, 0.72, 0.18),
    24: (0.10, 0.72, 0.18),
    25: (0.10, 0.72, 0.18),
    26: (0.07, 0.744, 0.186),
    27: (0.05, 0.76, 0.19),
    28: (0.03, 0.776, 0.194),
    29: (0.01, 0.792, 0.198),
}

# 文件路径
base_folder = "result_csvs2"


# 保护概率
def protect_rate(rates: dict):
    return {
        star: (rates[star][0], rates[star][1] + rates[star][2], 0) if star <= 17 else rates[star]
        for star in rates.keys()
    }


# 抓星概率
def cath_rate(rates: dict):
    return {
        star: (rates[star][0] * 1.05, rates[star][1] - (rates[star][0] * 0.05), rates[star][2])
        for star in rates.keys()
    }


# KMS新必成概率
def event_decrease_kms(rates: dict):
    return {
        star:
            (rates[star][0], rates[star][1] + (rates[star][2] * 0.3), rates[star][2] * (1 - 0.3))
            if 15 < star <= 21 else
            rates[star]
        for star in rates.keys()
    }


# MSEA新彼此概率
def event_decrease_msea(rates: dict):
    return {
        star:
            (rates[star][0], rates[star][1] + (rates[star][2] * 0.4), rates[star][2] * (1 - 0.4))
            if 15 < star <= 21 else
            ((rates[star][0], rates[star][1] + rates[star][2] * 0.2, rates[star][2] * (1 - 0.2))
             if 22 <= star <= 24
             else rates[star])
        for star in rates.keys()
    }


# -------------------------------
# 强化消耗金币公式
# -------------------------------
def attempt_cost(star, equip_level=250):
    fix = 200
    if star == 12:
        fix = 214
    if star == 13:
        fix = 157
    if star == 14:
        fix = 107
    if star == 17:
        fix = 150
    elif star == 18:
        fix = 70
    elif star == 19:
        fix = 45
    elif star == 21:
        fix = 125
    val = 1000 + (equip_level ** 3) * (star + 1) ** 2.7 / fix
    return round(val)


# 装备毁坏时时重置的星数
reset_to = {
    15: 12, 16: 12, 17: 12, 18: 12, 19: 12,
    20: 15, 21: 17, 22: 17, 23: 19, 24: 19,
    25: 19, 26: 20, 27: 20, 28: 20, 29: 20
}


def execute_simulate(target_star, apply_rates, apply_cost):
    batch_size = 10_000
    stars = np.full(batch_size, 12)
    total_cost_140 = np.zeros(batch_size, dtype=int)
    total_cost_150 = np.zeros(batch_size, dtype=int)
    total_cost_160 = np.zeros(batch_size, dtype=int)
    total_cost_200 = np.zeros(batch_size, dtype=int)
    total_cost_250 = np.zeros(batch_size, dtype=int)
    destroy_count = np.zeros(batch_size, dtype=int)
    attempt_count = np.zeros(batch_size, dtype=int)

    # cost_array = np.array([attempt_cost(s, 250) for s in range(15, 30)])
    # cost_map = {s: attempt_cost(s, 250) for s in range(15, 30)}

    success_rate = np.zeros(30)
    fail_rate = np.zeros(30)

    for s, (a, b, c) in apply_rates.items():
        success_rate[s], fail_rate[s] = a, b

    # print(r.random(batch_size))

    while np.any(stars < target_star):
        active_idx = stars < target_star
        active_stars = stars[active_idx]
        active_count = len(active_stars)

        attempt_count[active_idx] += 1
        total_cost_140[active_idx] += np.array([apply_cost[(s, 140)] for s in active_stars])
        total_cost_150[active_idx] += np.array([apply_cost[(s, 150)] for s in active_stars])
        total_cost_160[active_idx] += np.array([apply_cost[(s, 160)] for s in active_stars])
        total_cost_200[active_idx] += np.array([apply_cost[(s, 200)] for s in active_stars])
        total_cost_250[active_idx] += np.array([apply_cost[(s, 250)] for s in active_stars])

        r = np.random.default_rng().random(active_count)

        p_succ, p_fail = success_rate[active_stars], fail_rate[active_stars]

        succ_mask = r < p_succ
        destroy_mask = r > p_succ + p_fail

        active_stars[succ_mask] += 1
        active_stars[destroy_mask] = np.array([reset_to[s] for s in active_stars[destroy_mask]])
        # active_stars[destroy_mask] = 12

        stars[active_idx] = active_stars
        destroy_count[active_idx] += destroy_mask

    # print(destroy_count.mean())
    return pd.DataFrame({
        "attempt_count": attempt_count,
        "destroy_count": destroy_count,
        "meso_140": total_cost_140,
        "meso_150": total_cost_150,
        "meso_160": total_cost_160,
        "meso_200": total_cost_200,
        "meso_250": total_cost_250,
    })


# -------------------------------
# 主程序入口
# -------------------------------
if __name__ == '__main__':
    n_proc = os.cpu_count()

    # 默认抓星，3个模式位：1-保护，2-KMS活动，3-MSEA活动
    catch_rates = cath_rate(base_rates)
    rates = [
        catch_rates,  # 000
        protect_rate(catch_rates),  # 001
        event_decrease_kms(catch_rates),  # 010
        event_decrease_kms(protect_rate(catch_rates)),  # 011
        event_decrease_msea(catch_rates),  # 100
        event_decrease_msea(protect_rate(catch_rates)),  # 101
        None,  # 110
        None,  # 111
    ]
    rate_mode_name = ["无保护无活动", "保护无活动", "无保护KMS降炸", "保护+KMS降炸", "无保护MSEA降炸", "保护+MSEA降炸"]
    # 价钱，2个模式位，1-七折，2-保护
    levels = [140, 150, 160, 200, 250]
    stars = range(12, 30)
    prices = [
        {(star, level): attempt_cost(star, level) for star in stars for level in levels},  # 00
        {(star, level): round(attempt_cost(star, level) * 0.7) for star in stars for level in levels},  # 01
        {(star, level): attempt_cost(star, level) * (3 if 15 <= star <= 17 else 1)
         for star in stars for level in levels},  # 10
        {(star, level): round(attempt_cost(star, level) * (2.7 if 15 <= star <= 17 else 0.7))
         for star in stars for level in levels},  # 11
    ]

    for target_star in range(21, 30):
        # 4种模式位，1-七折活动，2-保护，3-KMS活动，4-MSEA活动
        for mode in range(0, 8):
            with ProcessPoolExecutor(max_workers=n_proc) as executor:
                batch_count = 10
                rate_mode = (mode >> 1)
                # if rate_mode > 5:
                #     continue
                # if (rate_mode & 0b100) != 0b100:
                #     continue
                price_mode = (mode & 0b11)
                print(time.strftime('%Y-%m-%d %H:%M:%S'),
                      "- {}星,{},七折:{}".format(target_star, rate_mode_name[rate_mode], (price_mode & 1 == 1)))

                apply_rate = rates[rate_mode]
                apply_cost = prices[price_mode]
                futures = [executor.submit(execute_simulate, target_star, apply_rate, apply_cost) for _ in
                           range(batch_count)]
                # for f in futures:
                #     f.add_done_callback(lambda _ : pbar.update(1))
                results = [f.result() for f in futures]
                df = pd.concat(results, ignore_index=True)
                # df = pd.DataFrame(results, columns=['attempt_count', 'destroy_count'])
                print("平均值={}".format(df["destroy_count"].mean()))
                print("方差={}".format(df["destroy_count"].var()))
                print("-----------")
                path = "result_new/{}-{}.csv".format(target_star, mode)
                df.to_csv(path, index=False)

                # print(np.mean(results))
