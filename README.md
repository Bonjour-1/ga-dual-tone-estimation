# 双频信号参数估计实验

使用实数编码遗传算法、随机搜索和 FFT 估计含噪双频信号的两个频率，并在不同信噪比下比较精度、收敛过程和运行时间。

## 运行

需要 Python 3.10+。

```bash
python -m pip install -r requirements.txt
python experiment.py
python make_flow.py
```

## 实验设计

- 仿真信号 60 组，信噪比为 0、10、20 dB，每组比较 5 种方法，共 300 条记录。
- 各方法使用相同观测信号；随机搜索与两种遗传算法使用相同目标函数评估预算（3,240 次）。
- 成功判据：按频率升序匹配后，两个估计频率的绝对误差均不超过 1 Hz。
- 数据均由仿真生成。随机种子、配置和运行环境见 `results/environment.json`。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| `experiment.py` | 信号生成、目标函数、优化方法、统计和绘图 |
| `make_flow.py` | 实验流程图 |
| `results/runs.csv` | 300 条逐次实验记录 |
| `results/convergence.csv` | 14,580 条迭代记录 |
| `results/summary.csv` | 分组统计 |
| `results/signals.npy` | 60 组观测信号、真值及随机种子 |
| `results/run.log` | 实验运行记录 |
| `figures/` | 五张结果图和一张流程图 |

核心程序包含确定性、边界约束、无噪声最优点及目标函数等价性自检。FFT 不直接调用迭代搜索目标函数，故记录中的目标函数评估次数为 0；运行耗时不应与搜索预算混为一谈。

## 数据字段

`signals.npy` 每行依次包含 SNR、样本编号、随机种子、两项频率、两项幅度、两项相位、128 个带噪观测值和 128 个无噪声参考值。频率单位为 Hz。
