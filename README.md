# 日前电力负荷预测与预测区间

应用统计学毕业设计，在研。研究任务是在每天零点同时给出当天 24 小时的聚合负荷预测，并刻画每个预测步的不确定性。这里保留课题早期工程的模型、特征、评估、实验入口与配置。

## 代码路线

| 环节 | 文件 | 主要问题 |
|---|---|---|
| 用户与时间轴 | [原始数据和预处理](src/load_forecasting/data) | 如何从多用户用电记录得到按小时对齐的聚合序列 |
| 多步样本 | [特征构造](src/load_forecasting/features) | 预测起点可以看到哪些历史值，各步使用哪些日历特征 |
| 模型 | [模型实现](src/load_forecasting/models) · [深度模型实验](src/load_forecasting/experiments/run_deep.py) | 如何在相同预测期比较统计模型、树模型、LSTM 和 Transformer |
| 评估 | [区间估计](src/load_forecasting/uncertainty) · [损失差异检验](src/load_forecasting/experiments/run_dm_test.py) · [消融](src/load_forecasting/experiments/run_ablations.py) | 除平均误差外，区间覆盖与模型差异随时间怎样变化 |

## 原工程入口

从 UCI Machine Learning Repository 获取 ElectricityLoadDiagrams20112014，按 [default.json](configs/default.json) 将原始表放在 `electricityloaddiagrams20112014/LD2011_2014.txt`。环境见 [pyproject.toml](pyproject.toml)、[基础依赖](requirements.txt) 和 [可选依赖](requirements-optional.txt)。

```bash
python run_pipeline.py --config configs/default.json
```

[实验调度](src/load_forecasting/experiments/run_pipeline.py) 默认依次运行审计、预处理、基线和探索性分析。`full` 另包含模型比较、区间和统计检验。数据处理结果和实验输出分别写入 `data/processed/` 与 `outputs/`。

## 研究进度

当前配置用 2013 年底以前的记录训练，2014 年上半年验证、下半年测试。这个版本的用户筛选还会参考完整观察期内的零值情况，后续需要仅按训练期确定用户池并复核结论。这里未附原始用户数据、毕业论文或最终实验结论。
