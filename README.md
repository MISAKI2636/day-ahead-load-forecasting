# 日前电力负荷预测与滚动区间校准

每天零点一次性预测当天 24 个小时的聚合用电负荷。我在应用统计学毕业设计中研究多步点预测与区间预测，重点检查用户筛选、输入特征和残差校准是否使用了预测时点之后的信息。课题仍在进行，当前已验证特征构造和区间更新的两个时间边界。

## 最小实验

从仓库根目录运行，建议使用独立的 Python 环境。本次在 Python 3.13.9 下验证，依赖版本范围见 [requirements.txt](requirements.txt)。

```bash
python -m pip install -r requirements.txt
python -B demo.py
```

**给未来 24 小时的观测值全部加 1,000，输入特征会变化吗？** 测试对同一预测起点重新构造 24 行样本，验证标签相应增加、所有输入列保持一致。另一个测试用两天的区间做滚动校准。第一天上界为 110，实测值为 114，当天修正量为 0，第二天才使用误差 4。

## 在真实数据上运行

从 UCI Machine Learning Repository 获取 ElectricityLoadDiagrams20112014，将解压后的原始文本放在 `electricityloaddiagrams20112014/LD2011_2014.txt`。仓库不含用户数据。路径和时间切分在 [default.json](configs/default.json) 中。

```bash
python run_pipeline.py --config configs/default.json
```

[实验入口](src/load_forecasting/experiments/run_pipeline.py) 默认执行数据审计、预处理、基线与探索分析。中间数据写入 `data/processed/`，表格和图形写入 `outputs/`。若要运行树模型、深度模型、区间、消融与统计检验，先安装 [扩展依赖](requirements-optional.txt)，再运行 `python run_pipeline.py full --config configs/default.json`。本次只验证示例与命令行帮助。

## 结果应如何解释

默认按时间划分，训练到 2013 年末，2014 年上半年验证，下半年测试。当前筛选用户时还会参考全时段的零值情况。即使预测特征通过扰动检查，这一步也可能引入未来信息。下一组对照将仅用训练期确定用户池，并固定同一预测目标比较各模型。

[个人复盘](NOTES.md) 和 [合成示例](demo.py) 是整理时补写的材料。第三方依赖和外部数据各自适用原有许可与使用条款。
