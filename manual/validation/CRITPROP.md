# CritProp：沸点、临界性质和沸点汽化焓核对

本轮用 CritProp v1.1.0 中标为实验数据的均值对照两套 MG 参数。输入为 5,344 个不同分子、7,635 个分子与性质组合。没有根据对照结果修改 SMARTS、系数或参数集选择。**这是外部数据对照，不是独立测试集精度。** 原始 MG 回归清单未取得，CritProp 引用的资料也有早于 2012 年的记录；无法排除分子或参考值重叠。

## 总体结果

[完整分组 CSV](critprop-paired.csv) 共 72 行。两套拟合对本批次可预测的样本完全相同。表中每个误差格按 **Stepwise / Simultaneous** 排列，单位与该行性质一致。覆盖率分母是该项有实验参考值的记录数，不是整个数据集的分子数。

| 性质 | 共同可预测 / 有参考值 | 覆盖率 | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| 正常沸点 / K | 4967 / 5188 | 95.74% | 11.411 / 11.464 | 20.846 / 20.673 | 0.964 / 0.964 |
| 临界温度 / K | 1007 / 1116 | 90.23% | 21.435 / 21.434 | 40.321 / 40.319 | 0.883 / 0.883 |
| 临界压力 / bar | 869 / 964 | 90.15% | 2.776 / 2.472 | 6.805 / 6.034 | 0.806 / 0.847 |
| 正常沸点汽化焓 / (kJ/mol) | 283 / 367 | 77.11% | 1.930 / 1.936 | 3.285 / 3.287 | 0.883 / 0.882 |

- 在本批次，Simultaneous 的临界压力总体 MAE 较低，但烷烃和芳烃子集的 MAE 反而是 Stepwise 较低。不据此切换全局默认参数。
- 两套参数均能计算 403/403 条芳烃沸点，但仅能计算 19/35 条芳烃沸点汽化焓。其余 16 条缺少相应系数。例如异丙苯的 `f_022`、`s_066` 在该属性上缺参。
- 66 个不含碳的分子单列为 `carbon-free`，仍计入总体。这一组的临界温度只有 13/42 条可预测，两套的 MAE 都约为 135 K。能返回数值不代表模型适用。评估燃料或溶剂时应结合具体类别，不能把所有分子合并后的误差作为适用域保证。

未给出预测的原因按**本项性质**核对，不将同一分子其他列的缺参计入：

| 性质 | 一阶未分配 | 本项缺参 | 公式超出定义域 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| Tb | 49 | 171 | 1 | 221 |
| Tc | 35 | 70 | 4 | 109 |
| Pc | 33 | 62 | 0 | 95 |
| 沸点汽化焓 | 24 | 60 | 0 | 84 |

## MG 状态回放

启用 `extended=True` 后，对两套模型各按分子统计一次。状态反映整行基础及扩展性质，并不限于上表四项；例如，缺少溶解度参数也可能导致 Partial。它不是目标性质的错误率或置信水平。逐条 JSON 的 `reason` 对应无法预测的目标列，`warning` 对应有值但需检查的目标列，`domain_warning` 对应分子结构。

| 参数集 | No flags | Partial | Review | Unavailable | Failed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stepwise | 2592 | 2003 | 648 | 49 | 52 |
| Simultaneous | 2504 | 1949 | 790 | 49 | 52 |

两套参数均对 66 个无碳分子保留结构提示，即使该行没有可用估计或已失败。与加入提示之前的基线比较，15,270 条模型与参考值组合的预测值、残差、共同样本资格以及全部汇总指标不变。若筛选某项性质，请检查该列及其说明，不要仅保留 `no_flags` 后沿用原覆盖率。

## 复现

在 [Zenodo 记录 8072892](https://zenodo.org/records/8072892) 的 Files 中只需下载 `CritProp_v1.1.0.zip`，放在仓库的 `build` 目录中（没有则先创建）。不需要模型权重或 QM 文件。以下命令在已安装 Groupy 的源码目录运行，输出必须是新文件：

```powershell
python -m scripts.prepare_critprop build/CritProp_v1.1.0.zip --output build/critprop.csv
python -m scripts.validate_properties build/critprop.csv --output build/critprop.json --paired-csv build/critprop-paired.csv
```

- 环境：Groupy 3.1.0.dev0、Python 3.11.11、RDKit 2024.09.5。导入脚本先校验压缩包 SHA-256：`14c1f8e20a7cbe41ab235f3ece98608b43936f591bc487c635a72443e9d65bd9`。源站公布的 MD5 为 `0962dcd12b6cab5fe3ef6d20285deece`。
- 只读取压缩包中 `all_data/experimental_data/critprop_data_with_all_info_expt.csv` 的四列均值，拒绝带 `-est` 的来源。没有使用预训练估计值、预计算特征或作者模型的预测。原表共 5,680 行，336 行在四项上都没有值。每个非空均值权重相同，不对原始来源重复计权，不按标准差加权。
- `source` 保留数据集 DOI、从 0 开始的 CSV 数据记录号和此性质的参考编号，按包内 `all_data/reference_info.md` 回查。记录 532 的同一 SMILES 重复了两行，5184 有前导空行。按单元格去空行并合并完全相同的行；若有不同结构或规范化后分子重复，停止处理。
- `Tb mean (K)`、`Tc mean (K)`、`Pc mean (bar)` 分别对应 `Tb/K`、`Tc/K`、`Pc/bar`。`dHvap mean (kJ/mol)` 采用 `delta_Hvap_Tb/(kJ/mol)`，**不使用** 298 K 的 `delta_Hvap/(KJ/mol)`。
- JSON 保留每条记录及失败原因；CSV 为共同样本汇总，空类别代表所有分子，空指标代表未定义，保留六位小数。仓库只包含汇总及导入工具，不分发原始压缩包和逐条数据。

## 分类口径

仅为这次验证定义的互斥子集，按 RDKit 原子、芳香性和键型划分，不依赖 MG 是否能成功分配基团。

- 纯烃中，含芳香原子归为芳烃；其余仅含单键的按是否含环分为环烷烃和烷烃。
- 只含碳、氢、氧且只有一个氧的分子中：羟基连到饱和碳归为醇；氧连接两个饱和碳归为醚；羰基碳连两个碳归为酮。例如苯酚和苯甲醚不进入醇和醚子集。
- 无碳单列；带形式电荷或自由基的含碳分子及其余结构归入 `other`。分类不是完整官能团标注，也不更改 Groupy 的匹配逻辑。

## 来源

S. Biswas、Y. Chung、J. Ramirez、H. Wu、W. H. Green (2023)，[Predicting Critical Properties and Acentric Factors of Fluids Using Multitask Machine Learning](https://doi.org/10.1021/acs.jcim.3c00546)，JCIM 63, 4574–4588。[CritProp v1.1.0](https://doi.org/10.5281/zenodo.8072892) 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。Groupy 的处理包括选择四项均值、修整换行、分类、计算预测残差及分组汇总。
