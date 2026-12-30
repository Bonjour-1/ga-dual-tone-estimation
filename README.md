# 双频信号参数估计课程实验

- 运行：Python 3.10+，安装 numpy 与 matplotlib；`python experiment.py`。
- 本项目使用程序生成的仿真数据，不含任何真实患者、医学或第三方私人数据。
- 实验随机种子、参数和实际软件环境见 results/environment.json。
- results/runs.csv：60组信号，每组5个算法，共300条实测结果；频率单位Hz。
- results/convergence.csv：3个搜索法的最优历史，按真实目标函数调用次数；共14,580条。
- results/summary.csv：按噪声与方法汇总。成功 = 两个估计频率与按大小排序后的真值的绝对误差均不超过1 Hz。
- results/signals.npy：每行 snr, case, seed, f1, f2, A1, A2, phase1, phase2；后128列为带噪观测，再后128列为无噪声参考。所有算法共享这批信号。
- figures/：由程序生成的5张真实实验图。
- FFT不直接调用搜索目标函数（表中eval=0）；其耗时与随机/GA的预算区别说明见正文。
- 核心代码包含确定性、边界约束、无噪声最优点及目标函数等价性自检。适应度计算采用四变量正规方程，最终使用lstsq解幅相。
- 报告与代码由AI辅助产生，使用者应运行、理解、核对并依课程要求注明贡献；未编造小组成员分工。
