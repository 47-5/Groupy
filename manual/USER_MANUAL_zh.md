# Groupy 用户手册

[English](USER_MANUAL_en.md) · 适用版本 **3.1.0.dev0** · 2026-12-12

[快速上手](#start) · [安装](#install) · [桌面操作](#gui) · [结果状态](#mg-status) · [性质与单位](#properties) · [基团](#groups) · [指纹](#fingerprints) · [精度](#validation) · [交互菜单](#interactive) · [命令行](#cli) · [Python](#python) · [案例](#examples) · [进阶功能](#extras) · [排错](#faq) · [旧版迁移](#compatibility) · [引用](#citation)

## 1. 选择运行方式

Groupy 用 SMILES 表示分子结构。输入一个分子或一张表，就可以用 Marrero–Gani（MG）基团贡献法估算纯物质性质，也可以只统计基团、查看它们在结构中的位置，或导出分子指纹。

| 运行方式 | 用乙醇（`CCO`）试一次 | 适用场景 |
| --- | --- | --- |
| [桌面 GUI](#start) | 双击 `Groupy.exe` 或运行 `Groupy-GUI`，输入 `CCO` 并点 **Calculate Properties** | 查看结构、核对基团、浏览并导出结果 |
| [终端交互菜单](#interactive) | 运行 `Groupy`，依次输入 `1` 和 `CCO` | 按提示操作，不必记住命令参数 |
| [命令行 CLI](#cli) | 在终端运行 `Groupy predict --smiles "CCO"` | 一次执行、批处理、服务器脚本 |
| [Python API](#python) | 在 Python 中先执行 `from groupy.api import predict_smiles`，再执行 `print(predict_smiles("CCO")["Tb/K"])` | 在脚本或 Notebook 中直接处理结果 |

四种方式使用默认参数时，乙醇的 `Tb/K` 都是 **313.569**。只有 Windows 桌面包时可直接使用第一种；终端命令和 Python 接口需要先[安装 Python 包](#install)，再激活安装时使用的环境。

- **第一次使用 Windows 版**：先用乙醇确认程序能运行，再试[批量导入](#examples)。
- **要判断结果能否用于研究**：先看[目标列的提示](#mg-status)，再查[同类物质的误差](#validation)。
- **要复现已有计算**：保留原始输入，核对[参数集、指纹版本和单位](#compatibility)。本版内置两套 MG 拟合，没有附带机器学习权重。

<a id="start"></a>

## 2. 快速上手：预测乙醇的正常沸点

1. 将 Windows 桌面版压缩包**完整解压**到一个新目录。保留 `Groupy.exe` 旁边的 `_internal` 文件夹，双击 `Groupy.exe`。只有源码时请先看[安装](#install)。
2. 在左上方输入 `CCO`。右侧应出现两段键线和末端的 OH，代表乙醇。SMILES 区分大小写，`O` 是字母，不是数字零。
3. 保留 `MG - Stepwise` 和已勾选的 `Hydrocarbon check`，不要勾选 `Extended MG`。点击 **Calculate Properties**。
4. 找到表格中的 `Tb/K`。本版输出 **313.569 K**。点击 **Export CSV**，另存为 `ethanol.csv`。

![乙醇单分子预测：左侧输入 CCO、选择逐步回归并查看 Tb/K，右侧显示结构和 No flags](images/quickstart.png)

*图 1. 结果表可横向滚动。右侧说明为什么乙醇没有烃类专用结果。313.569 K 用于核对程序和设置，是模型输出，不是实测沸点。*

<a id="install"></a>

## 3. 安装与启动

**桌面版**不需要另装 Python。本文对应上述开发版本；旧的可执行文件不会随源码自动更新。下载的是源码压缩包、找不到 `Groupy.exe` 时，请按下面的方式安装，或向发布者索取对应的桌面版。

**命令行和 Python 用户**需要 Python 3.10 或以上。打开能使用 Conda 的终端，进入包含 `pyproject.toml` 的[项目根目录](../README.md)。推荐独立环境：

```powershell
conda create -n groupy_env -c conda-forge python=3.11 rdkit pandas numpy openpyxl tqdm joblib
conda activate groupy_env
python -m pip install -e .
Groupy models
```

需要图形界面时，在同一环境执行：

```powershell
python -m pip install -e ".[gui]"
Groupy-GUI --check
Groupy-GUI
```

以后只需激活该环境并运行 `Groupy-GUI`。`Groupy` 是安装后的命令行入口，与双击启动的桌面程序不同。基础计算和二维预览不需要 Open Babel。自行生成 Windows 发行包请看[打包说明](WINDOWS_BUILD.md)。

<a id="gui"></a>

## 4. 桌面界面

### 输入与导入

每行一个 SMILES，不写名称、序号或注释。粘贴后预览第一条非空输入；它若无效，程序不会自动寻找下一个有效分子。也可点击 **Import File** 载入文件，替换当前输入。

| 格式 | 要求 | 可直接试用 |
| --- | --- | --- |
| TXT | UTF-8，无表头，一行一个 SMILES | [五种状态](samples/diagnostics.txt) |
| CSV | 逗号分隔，第一行包含小写列名 `smiles` | [四种烃](samples/fuels.csv) |
| XLSX | 第一个工作表的首行包含 `smiles`，分子列建议设为文本 | 将上面的 CSV 另存为 XLSX |

程序只读取 `smiles` 列，不复制名称、实验值或自定义 ID。部分输出会将 SMILES 规范化，例如 `CC(=O)OC` 变成 `COC(C)=O`。**保留原表和输入顺序**，不要仅凭字符串回连结果。

### 计算与导出

| 要做的事 | 操作 | 哪些设置有效 |
| --- | --- | --- |
| 预测性质 | **Calculate Properties** | `Model` 选择逐步拟合或同步拟合；`Extended MG` 增加性质与可用区间；`Hydrocarbon check` 限制烃类派生项 |
| 统计基团 | **Count Groups** | `Fingerprint` 选择规则；`Show zero groups` 展开未出现的基团；`Include SMILES` 保留结构列 |
| 核对结构 | 选中结果行；统计后点非零基团单元格 | 右侧显示对应二维结构，基团匹配见[图 3](#groups) |
| 保存全部结果 | **Export CSV** | 按原始顺序写出当前结果，点击表头排序仅改变显示 |
| 只保存失败项 | **Export Errors** | 仅导出有 `error` 的行，含从 0 开始的 `sample_id`、输入 SMILES 和错误信息 |

切换设置或编辑输入后要重新计算。两项任务共用结果表，要保留两份结果请先导出再切换。运行中点击 **Cancel** 后等待当前处理停止，上一次完成的结果仍保留。

<a id="mg-status"></a>

### 如何读 MG status

导入 [diagnostics.txt](samples/diagnostics.txt)，按图 1 的默认设置计算。点第二行（`Sample 1`），将右侧说明与空白的 `Tb/K` 对照。

![五条样本的 MG 状态：戊二酸为 Partial，右侧指出 t_001 缺少沸点参数，临界温度仍有值](images/diagnostics.png)

*图 2. 五条输入只有一条解析失败。戊二酸的正常沸点缺参，但临界温度仍有估计值 807.356 K。*

| Sample | 输入 | 界面 / CSV 的 `prediction_status` | 怎么处理 |
| ---: | --- | --- | --- |
| 0 | `OO` | Review / `review` | 这里分子不含碳。先看结构警告和具体性质提示，不能因有数值就采信。 |
| 1 | `O=C(O)CCCC(=O)O` | Partial / `partial` | `t_001` 缺少部分系数。逐列检查，缺失值不能补零。 |
| 2 | `CCO` | No flags / `no_flags` | 未触发已实现的检查，不保证准确。按选项跳过的列仍可为空。 |
| 3 | `invalid` | Failed / `error` | 先读 `error`，修正结构后重算。问号 `?` 不是数值。 |
| 4 | `CN(C)C` | Unavailable / `unavailable` | 能识别分子，但本次没有可用的直接 MG 性质。摩尔质量仍可显示。 |

同一行满足多个条件时，按 `error → unavailable → review → partial → no_flags` 的顺序显示一个状态。**Export Errors 只会导出 Sample 3**。筛选某一性质时还要检查以下列：

- `domain_warning`：无碳、净电荷非零或有未配对电子等结构提示。空白不代表处于经过验证的适用域。
- `property_notes`：按输出列名给出的原因，Python 中是字典，CSV 中是 JSON。即使有数值，温度顺序异常（如 Tm ≥ Tb）、负溶解度参数等也值得复查。
- `note` 是简要备注；`error` 在失败时说明原因。跳过非烃类派生项、逐步拟合不支持的自燃温度或没有沸点区间，本身不会使一行变成 `partial`。

<a id="properties"></a>

## 5. 性质、单位与空值

### 默认输出

下表保留程序的实际拼写（包括 `KJ`）。温度都是开尔文，换成摄氏度时减去 273.15。第 2 至 12 项是 11 个直接 MG 估计，其余为结构计算或派生量。

| 原始列名 | 含义与单位 |
| --- | --- |
| `molar_mass` | 摩尔质量，g/mol，按结构计算 |
| `flash_point/K` | 闪点，K |
| `Tm/K` | 熔点，K |
| `Tb/K` | 正常沸点，K |
| `Tc/K` | 临界温度，K |
| `Pc/bar` | 临界压力，bar |
| `Vc/(cm3/mol)` | 临界摩尔体积，cm³/mol |
| `delta_G/(KJ/mol)` | 生成吉布斯自由能，kJ/mol |
| `delta_Hf/(KJ/mol)` | 生成焓，kJ/mol |
| `delta_Hvap/(KJ/mol)` | **298 K** 汽化焓，kJ/mol |
| `delta_Hfus/(KJ/mol)` | 熔化焓，kJ/mol |
| `molar_volume/(cm3/mol)(default298K)` | 液体摩尔体积，默认 298 K，cm³/mol |
| `density/(g/cm3)` | 液体密度，摩尔质量除以液体摩尔体积，g/cm³ |
| `delta_Hc/(KJ/mol)` | 烃类燃烧放热量，kJ/mol，通常为正，注意与带符号反应焓的区别 |
| `mass_calorific_value_h/(MJ/kg)` | 烃类质量热值，MJ/kg |
| `ISP` | 历史经验比冲估计，s |

默认只对烃类计算最后三项；缺生成焓时也无法计算。关闭 `Hydrocarbon check` 不会扩展经验式的适用范围。缺液体摩尔体积时密度也留空。

### 勾选 Extended MG 后新增的列

| 原始列名 | 含义与单位 |
| --- | --- |
| `logKow` | 正辛醇/水分配系数的常用对数，无量纲 |
| `delta_Hvap_Tb/(kJ/mol)` | **正常沸点**下的汽化焓，kJ/mol |
| `delta_Svap_Tb/(J/mol/K)` | 正常沸点下的汽化熵，J/(mol·K) |
| `Hansen_D/(MPa^0.5)` | Hansen 色散分量，MPa½ |
| `Hansen_P/(MPa^0.5)` | Hansen 极性分量，MPa½ |
| `Hansen_H/(MPa^0.5)` | Hansen 氢键分量，MPa½ |
| `Hildebrand/(MPa^0.5)` | Hildebrand 溶解度参数，MPa½，独立拟合 |
| `acentric_factor` | 偏心因子，无量纲 |
| `autoignition_temperature/K` | 自燃温度，K，仅同步拟合 |
| `Tb_standard_error/K` | 参数协方差传播得到的正常沸点标准误，K |
| `Tb_95_low/K` | 正常沸点 95% 置信区间下限，K |
| `Tb_95_high/K` | 正常沸点 95% 置信区间上限，K |

**区间只适用于一部分分子。** 使用 `MG - Simultaneous`，勾选 `Extended MG`，并且所有非零基团都落在论文表 7 的协方差子矩阵内，才可能得到最后三列。[案例 D](#interval) 对比了有区间和无区间的两行。它描述参数传播带来的不确定度，不是新实验值的预测区间，也不覆盖基团误判。

**空白不等于零。** 某个已计入基团若缺少该性质的参数，或该性质的公式无定义，Python 返回 `None`，JSON 显示 `null`，CSV 和表格留空。参数表中明确给出的零贡献仍按零计算。整行失败则先检查 `error`。

<a id="groups"></a>

## 6. 基团贡献与结构高亮

MG 将各基团出现次数乘以该性质的系数，再按相应公式换算为性质。不同性质的系数和公式不同。以乙醇为例，`CCO` 的一阶计数为 `f_001`（CH₃）、`f_002`（CH₂）、`f_029`（OH）各一次。计数相同，换一套拟合参数仍会得到不同的正常沸点。

导入 [groups.txt](samples/groups.txt)，保留 **Current**，点击 **Count Groups**。在第 4 行阿司匹林上点击 `f_032` 列的数字 **1**，观察右侧红色圆点。

![阿司匹林的 f_032 高亮：四个原子分别为芳环连接碳、羧基碳和两个氧](images/groups.png)

*图 3. `f_032` 是 aC–COOH，包含与羧基直接相连的芳环碳。对比第一行乙酸的 `f_031`，它仅表示 COOH。红色圆点表示计入的原子，红色氧元素符号本身不表示选中。*

| 层次 | 列范围 | 作用 |
| --- | --- | --- |
| 一阶 | `f_001` 至 `f_220` | 按优先级分配基本结构单元，不重复分配同一原子 |
| 二阶 | `s_001` 至 `s_130` | 补充相邻基团及取代位置等信息 |
| 三阶 | `t_001` 至 `t_074` | 描述更长程的组合及环系等结构特征 |

高阶匹配可以部分重叠；同阶完全包含时保留较大的集合。高亮显示**最终计数采用的原子**，不是所有原始 SMARTS 命中。论文给出的是基团定义，SMARTS 是 Groupy 的实现。可查 [424 个基团的编号、文献位置和正反例](../tests/data/mg_groups.tsv)及[匹配核对记录](GC_AUDIT.md)。

<a id="fingerprints"></a>

## 7. 导出 424 维基团指纹

指纹是按一阶、二阶、三阶顺序排列的 **220 + 130 + 74 个整数计数**，不是二进制向量。默认表格只展示本批次出现的基团，成功行中未列出的基团计数为零。

1. 新任务选 `Current`。只有复现使用 Groupy 3.0.0 规则的旧模型输入时才选 `Legacy (3.0.0)`。此开关不影响性质预测。
2. 勾选 `Show zero groups`、取消 `Include SMILES`，重新点 **Count Groups**。先核对输入和失败记录，再导出 CSV。
3. 训练或推理建议用[严格导出命令](#cli)。确认 **424 列、列顺序以及行数**，另存行号与原 SMILES 的对应表。指纹本身不含规则版本。

旧版的宽松模式可能产生无效向量。GUI 的显示选项不等同于 `--strict`。不要将含 `error` 的行或未分配原子（`f_218`）当成正常的全零特征。

<a id="validation"></a>

## 8. 如何判断预测是否可靠

优先在与目标分子结构相近、测量条件一致的样本上核对**目标性质**。两套参数来自同一种方法，数值接近不代表相互独立验证。盐、混合物和含多个不相连片段的输入不应当作单一中性纯物质使用。

![正十四烷至正三十烷熔点对比：两套参数的预测曲线均低于实测曲线，短链一端偏差更大](images/melting-zh.png)

*图 4. [实测值与来源](validation/README.md)来自 Mehling 等（2025）表 1。两个拟合都低估了这 17 种正构烷烃的熔点。正十四烷的 Stepwise 结果为 229.050 K，实测为 278.8 K；该行仍是 No flags。*

### 已核对的六项性质

前四行来自 [CritProp 对照](validation/CRITPROP.md)（5,344 个不同分子），后两行来自[另一组 23 个纯物质](validation/fusion.csv)，其中包含图 4 的 17 个分子。每个统计格依次为 **Stepwise / Simultaneous**，只比较两套参数都能预测的记录。

| 性质 | 共同有预测 / 有实测 | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Tb (K) | 4967 / 5188 | 11.411 / 11.464 | 20.846 / 20.673 | 0.964 / 0.964 |
| Tc (K) | 1007 / 1116 | 21.435 / 21.434 | 40.321 / 40.319 | 0.883 / 0.883 |
| Pc (bar) | 869 / 964 | 2.776 / 2.472 | 6.805 / 6.034 | 0.806 / 0.847 |
| ΔHvap(Tb) (kJ/mol) | 283 / 367 | 1.930 / 1.936 | 3.285 / 3.287 | 0.883 / 0.882 |
| Tm (K) | 23 / 23 | 34.630 / 31.509 | 40.825 / 38.808 | −1.793 / −1.524 |
| ΔHfus (kJ/mol) | 23 / 23 | 6.016 / 6.413 | 8.281 / 8.377 | 0.825 / 0.821 |

- 覆盖率是有预测的比例。例如 Tb 为 4967/5188，即 95.74%，**不是准确率**。MAE 是平均绝对误差，RMSE 对大误差更敏感，两者单位同该行性质。R² 为负表示在这一组数据上，平方误差比用组内实测均值预测还大。
- 这里未排除与历史拟合样本重叠，不能作为独立测试集成绩。同步拟合的 Pc 总体 MAE 更小，但[按类别拆分](validation/critprop-paired.csv)后，烷烃和芳烃并非如此。没有一套参数在所有任务上都更好。
- 对其他性质不要套用上表的误差。自燃温度超出原论文图 S7(r) 的绘图范围时程序会提示；绘图范围不是经验证的适用域。闪点、自燃温度等估计不能代替实测安全数据。

## 9. 在终端中使用 Groupy

<a id="interactive"></a>

### 9.1 交互菜单：按提示输入

激活[安装环境](#install)后，在终端运行 `Groupy` 或 `Groupy interactive`，两者进入同一个菜单。看到 `what to do?` 后输入选项，按回车确认。后续提示直接输入 SMILES 或路径，不要额外加引号。

**示例：先算乙醇的性质，再统计基团。** 以下是同一次会话中依次输入的内容，每次看到提示时输入一行：

```text
1
CCO
n
2
CCO
y
n
q
```

- `1 → CCO → n`：查看性质，找到 `'Tb/K': 313.569`。回答 `n` 表示不导出，随后返回主菜单。
- `2 → CCO → y → n`：在 `clear mode?` 回答 `y`，只显示非零基团：`{'f_001': 1, 'f_002': 1, 'f_029': 1}`。若要显示全部 424 个计数，改答 `n`。最后一个 `n` 表示不导出。
- `q`：在主菜单退出。若之前在导出提示处回答 `y`，本例的文件名分别为 `CCO_calculate.csv` 和 `CCO_count.csv`。

| 主菜单 | 功能 | 提示或输出 |
| --- | --- | --- |
| `0` | 查看三维结构 | 再选 `1` 输入 SMILES，或 `2` 输入文件路径和格式。需要图形桌面及 [ASE](#extras)。 |
| `1` / `2` | 单分子性质 / 基团统计 | 输入 SMILES，再按上例选择是否导出。 |
| `3` / `-3` | 批量计算性质 / 并行计算 | `batch_calculate_results.csv` / `batch_calculate_results_mpi.csv` |
| `4` / `-4` | 批量统计基团 / 并行统计 | `batch_count_result.csv` / `batch_count_result_mpi.csv` |
| `5` | 生成 XYZ、Gaussian 输入或转换文件 | 子菜单中 `help` 列出格式，`0` 返回主菜单。转换依赖见[进阶功能](#extras)。 |
| `q` | 退出程序 | 在主菜单输入小写 `q`。 |

**批处理示例**：从项目根目录启动菜单，选 `3`，输入 `manual/samples/fuels.csv`。当前工作目录会生成含 4 行数据的 `batch_calculate_results.csv`。文件名固定，重跑前先移走要保留的结果。输入表请去掉空行：批量性质计算跳过空记录，批量计数保留它们。

选 `-3` 或 `-4` 时，文件路径之后还会询问并行任务数和批大小，例如依次输入 `2`、`auto`。菜单中的 `mpi` 是历史名称，当前使用 joblib 在本机并行，不需要 `mpirun`。

**旧菜单不等于旧算法。** 菜单使用当前基团规则和默认逐步拟合。要切换模型、查看扩展性质或[可靠性提示](#mg-status)，请用 GUI、`Groupy predict` 或 Python API。菜单的统计 CSV 带有 `index` 等额外列；只要 424 列指纹或需要 Legacy 规则时，见下一节的[严格导出](#cli)。

<a id="cli"></a>

### 9.2 命令行：直接执行子命令

以下命令在源码根目录执行。含括号等特殊字符的 SMILES 和含空格的路径要加引号。`predict` 和 `count` 用 `--smiles` 或 `--input` 二选一；不写 `--output` 时显示 JSON。请为结果选择新文件名，以免覆盖。

```powershell
Groupy --help
Groupy models
Groupy predict --smiles "CCO"
Groupy predict --input manual/samples/fuels.csv --output predictions.csv
Groupy predict --model mg-simultaneous --extended --input manual/samples/tb_interval.txt --output intervals.csv
Groupy count --smiles "CC(=O)O"
Groupy count --input manual/samples/groups.txt --output groups.csv
```

**严格导出矩阵**：前一条用于新任务，后一条用于回放旧规则。这组输入均有效，两份结果各有 4 行数据、424 列。`--strict` 会在首次失败时以非零状态退出，不写本次的结果；旧文件可能仍在，不能只看文件是否存在。

```powershell
Groupy count --input manual/samples/fuels.csv --strict --include-zero --no-smiles --output current.csv
Groupy count --input manual/samples/fuels.csv --fingerprint-version legacy --strict --include-zero --no-smiles --output legacy.csv
```

**需要旧列布局时**用 `calculate`。参数名是 `step_wise` 或 `simultaneous`，不是 `predict` 的模型 ID。两种性质命令均支持 `--extended` 与 `--no-check-hydrocarbon`；后者只取消烃类筛选，通常应保留默认检查。

```powershell
Groupy calculate --smiles "CCO" --parameter-type step_wise
Groupy calculate --input manual/samples/fuels.csv --parameter-type simultaneous --extended --output properties.csv
```

各子命令可加 `--help` 查看选项，例如 `Groupy count --help`。

<a id="python"></a>

## 10. Python API

下列代码段可以分别从源码根目录运行。新项目推荐 `groupy.api`。

### 预测单个分子

```python
from groupy.api import list_models, predict_smiles

print(list_models())
row = predict_smiles("CCO", model="mg-simultaneous", extended=True)
print(row["Tb/K"], row["prediction_status"])  # 323.381 no_flags
print(row["property_notes"].get("Tb_95_low/K"))
```

### 保留失败行并按目标列核查

```python
from groupy.api import load_smiles_file, predict_many_smiles, write_records_csv

inputs = load_smiles_file("manual/samples/diagnostics.txt", preserve_missing=True)
rows = predict_many_smiles(inputs)
write_records_csv(rows, "diagnostics.csv")

for row in rows:
    i = row["sample_id"]
    if "error" in row:
        print(i, inputs[i], row["error"])
        continue
    key = "Tb/K"
    print(i, row["prediction_status"], row[key], row["domain_warning"],
          row["property_notes"].get(key, ""))
```

`sample_id` 是从 0 开始的原始输入位置。`model_id` 区分参数集，内置 MG 的 `model_version` 是 Groupy 版本，`fingerprint_version` 是指纹规则。批量接口传列表等可迭代对象，不要把一条字符串当作一批。

### 原子编号与严格指纹

```python
from groupy.api import count_many_smiles, count_smiles, write_records_csv
from groupy.gp_counter import Counter

print(count_smiles("CC(=O)O"))
counter = Counter()
print(counter.matched_atoms("CCO")["f_029"])  # [(2,)]
vector = counter.get_group_fingerprint("CCO")
assert len(vector) == 424

matrix = count_many_smiles(
    ["CC(=O)O", "CCO"], fingerprint_version="current",
    include_zero=True, include_smiles=False, strict=True, continue_on_error=False,
)
assert len(matrix) == 2 and all(len(row) == 424 for row in matrix)
write_records_csv(matrix, "features.csv")
```

`matched_atoms` 从 0 编号，以实际用于计数的分子为准，不是 SMILES 的字符位置。`count_many_smiles` 默认保留错误行；同时使用 `strict=True`、`continue_on_error=False` 才明确要求严格检查且首错即停。要回放旧向量可用 `Counter(fingerprint_version="legacy").get_group_fingerprint("CCO", strict=True)`。

### 兼容脚本与底层类

```python
from groupy.api import calculate_many_smiles, calculate_smiles
from groupy.gp_calculator import Calculator
from groupy.gp_counter import Counter

print(calculate_smiles("CCO", parameter_type="step_wise")["Tb/K"])
print(calculate_many_smiles(["CCO", "CCCCCC"], parameter_type="simultaneous")[0]["Tb/K"])
path = "manual/samples/fuels.csv"
Calculator().calculate_mols(path, properties_file_path="calc.csv", verbose=False,
                            continue_on_error=False)
Counter().count_mols(path, count_result_file_path="counts.csv", add_smiles=True,
                     verbose=False)
```

`calculate_smiles` 和 `calculate_many_smiles` 保留原列布局。需要模型信息、行号和结构化诊断时改用 `predict_smiles` 和 `predict_many_smiles`。更多接口约定见[模型说明](PREDICTION_MODELS.md)。

<a id="examples"></a>

## 11. 四个可复现案例

以下输入均在 [samples](samples/) 下。网页上请下载文件原文，不要将网页另存为 TXT。对照值来自本版程序，用于复现操作，不是实验参考值。

### A. 批量比较四种烃

导入 [fuels.csv](samples/fuels.csv)，用默认 **MG - Stepwise** 计算，导出 `predictions.csv`。核对 `sample_id` 和下面三列，再按 `Tb/K` 从高到低排序。表格第一行应为甲苯，导出文件第一条仍是正己烷。

| Sample | 物质 | SMILES | Tb/K | Tc/K | Pc/bar |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | 正己烷 | `CCCCCC` | 344.807 | 503.943 | 30.9504 |
| 1 | 环己烷 | `C1CCCCC1` | 353.231 | 559.774 | 40.6732 |
| 2 | 甲苯 | `Cc1ccccc1` | 390.552 | 597.392 | 41.7828 |
| 3 | 异辛烷 | `CC(C)CC(C)(C)C` | 369.116 | 542.477 | 26.6771 |

### B. 找出真正失败的输入

导入 [diagnostics.txt](samples/diagnostics.txt)，按默认设置计算并分别导出全部结果和错误。前者有 5 行数据，后者只有 `sample_id=3`。如果只需要正常沸点，再排除第 1 号和第 4 号样本的空值，单独复核第 0 号样本的警告。见[图 2](#mg-status)。

### C. 比较新旧基团规则

导入 [groups.txt](samples/groups.txt)，按[图 3](#groups)用 Current 统计并导出。切换到 Legacy 后再统计并另存。第一行乙酸 `CC(=O)O` 在 Current 中只有 `f_001=1` 和 `f_031=1`；Legacy 还计入 `s_017=1`。这是保留的历史差异，不要把两份指纹混在一起。

<a id="interval"></a>

### D. 复算文献表 6 的正常沸点与区间

导入 [tb_interval.txt](samples/tb_interval.txt)，选择 **MG - Simultaneous**，勾选 **Extended MG**，点击 **Calculate Properties**。向右滚动到 `Tb_standard_error/K`，再导出 CSV 对照精度。

![两条样本的沸点区间：第一条有标准误和上下限，乙醇对应的三个单元格为空](images/tb-interval.png)

*图 5. 首行虽然显示 Partial，但缺的是闪点等其他性质的参数，沸点区间仍可计算。界面显示时会舍入，以下数值来自 CSV。*

| 输入 | Tb / K | 标准误 / K | 95% 置信区间 / K |
| --- | ---: | ---: | --- |
| `Cc1ccc2ccc3ccccc3c2c1` | 619.089 | 3.3238 | 612.5726 至 625.6064 |
| `CCO` | 323.381 | 空白 | 空白，表 7 未覆盖所需基团 |

这里使用 Hukkerikar 等人表 7 印出的协方差子矩阵。文中报告标准误 3.30 K，按印刷数据复算为 3.3238 K，差异原因尚不能确定。见[复算过程](GC_AUDIT.md)。

<a id="extras"></a>

## 12. 可选进阶功能

以下功能需要源码环境，不在桌面版的两个主操作中。结构格式转换需先执行 `conda install -c conda-forge openbabel`。在可写目录中使用不同的输出名，避免覆盖已有文件。

### 从 SMILES 生成 XYZ 和 Gaussian 输入

```python
from groupy.gp_convertor import Convertor
from groupy.gp_generator import Generator

xyz_ok = Convertor.smi_to_xyz("CCO", xyz_path="ethanol.xyz")
gjf_ok = Generator().smi_to_gjf("CCO", gjf_path="ethanol.gjf", chk_path="ethanol.chk")
print(xyz_ok, gjf_ok)
```

两项成功时输出 `True True`。`.gjf` 和 `.chk` 路径不要包含括号。程序生成输入文件并在其中指定检查点路径，不会启动 Gaussian。使用前检查坐标、构象、电荷、自旋多重度、计算方法及资源设置。

### 格式转换与三维查看

生成 `ethanol.xyz` 后，先确认当前 Open Babel 同时支持输入和输出格式（应打印 `True True`），再转换：

```powershell
python -c "from openbabel import pybel; print('xyz' in pybel.informats, 'mol2' in pybel.outformats)"
Groupy convert --input ethanol.xyz --from xyz --to mol2 --output ethanol.mol2
```

需要独立三维查看器时，在源码根目录运行 `python -m pip install -e ".[viewer]"`。在有图形桌面的 Python 环境中执行 `from groupy.gp_viewer import Viewer`，再执行 `Viewer().view_mol("CCO", mol_type="smi")`，由 ASE 打开独立窗口。这不是主界面的二维预览。

<a id="faq"></a>

## 13. 故障排查

| 现象 | 先检查 |
| --- | --- |
| 双击后无法启动 | 完整解压到新文件夹；不要在压缩包中运行或混用不同版本的 `_internal`。源码环境用 `Groupy-GUI --check` 检查依赖。 |
| 找不到命令或缺 PySide6 | 确认激活了安装所用的环境，回到源码根目录执行[安装命令](#install)。 |
| 表格无法导入 | 核实扩展名、首个工作表、小写 `smiles` 表头和 CSV 分隔符。用 [fuels.csv](samples/fuels.csv) 对照。 |
| Invalid SMILES 或 Failed | 检查空行、括号、环编号、大小写和分隔符。多片段结构及一阶分配不完整也可能失败，不要随意删除电荷或片段。 |
| 预览正确但有空列 | 选中该行，悬停目标单元格，查看 `property_notes`。有二维结构不代表每种性质都有参数。 |
| 导出失败或行号错位 | 关闭占用目标文件的 Excel，换可写目录。按 `sample_id` 对照原输入，检查是否使用会跳过空行的旧接口。 |
| 能导入 Open Babel，但转换失败 | 在安装它的终端重新激活 Conda 环境，按上节检查格式。仅指定解释器路径时，部分格式依赖可能未加载。 |

<a id="compatibility"></a>

## 14. 从旧版迁移

- **列布局与行号**：`predict`、`count` 和 GUI 导入保留输入中的空记录。`Groupy calculate`、`Calculator.calculate_mols` 和默认的 `load_smiles_file` 会跳过空记录。例如 `CCO`、空行、`CCO` 在前者是三条记录，后者是两条。常规基团统计结果没有 `sample_id`。
- **指纹与性质**：Legacy 对应 Groupy 3.0.0 的 `7bd1d68`，仅用于统计和指纹。归档示例 386 行中有 56 行在新版发生变化，涉及 27 列。切换前用原训练数据复核。低层 `count_a_mol` 默认仍宽松，当前 `get_group_fingerprint` 默认严格。内置 MG 始终使用 Current，旧接口保留列布局不等于恢复旧数值。
- **单位与缺参**：结果表中的液体摩尔体积现按列名输出 cm³/mol，底层 `Calculator.molar_volume` 返回 L/mol。同步拟合的乙醇旧表为 0.057，新表为 56.9 cm³/mol。旧值已舍入，建议重算；不要简单乘 1000。缺参也不再按零贡献处理。

[3.0 手册](Groupy_manual.md)及其历史 CSV 仅用于回顾。[核对记录](GC_AUDIT.md)列出规则调整、限制和迁移依据。

<a id="citation"></a>

## 15. 引用与复现

使用软件时建议引用第 1 篇；报告 MG 结果时同时注明方法与参数来源（第 2、3 篇）。本实现使用 MG 部分，没有用原子连接指数模型填补缺参。

1. R. Liu, L. Wang, X. Zhang, G. Li. [Groupy: An Open-Source Toolkit for Molecular Simulation and Property Calculation](https://doi.org/10.1002/jcc.27527). *Journal of Computational Chemistry* **46** (2025), e27527.
2. J. Marrero, R. Gani. [Group-contribution based estimation of pure component properties](https://www.sciencedirect.com/science/article/pii/S0378381201004319). *Fluid Phase Equilibria* **183–184** (2001), 183–208.
3. A. S. Hukkerikar et al. [Group-contribution+ (GC+) based estimation of properties of pure components: Improved property estimation and uncertainty analysis](https://doi.org/10.1016/j.fluid.2012.02.010). *Fluid Phase Equilibria* **321** (2012), 25–43.

复现时记录 Groupy 版本或提交号、RDKit 版本、原始输入及预处理、模型 ID、指纹版本、扩展开关、烃类检查和失败记录。引用对照结果时另注明 [CritProp 论文](https://doi.org/10.1021/acs.jcim.3c00546)、[数据集](https://doi.org/10.5281/zenodo.8072892)或[熔融数据原始文献](validation/README.md)。数据许可不代表软件许可；本版本仓库未附独立软件许可文件，具体使用和再分发条款请向维护者确认。
