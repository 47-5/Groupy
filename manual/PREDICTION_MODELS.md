# Groupy 预测模型接入

## 内置模型

两个 ID 是同一 MG 方法的不同参数拟合，不是两套机器学习权重。默认 `mg-stepwise`，另一套是 `mg-simultaneous`。旧的 `calculate_smiles`、`calculate_many_smiles` 和 `Groupy calculate` 保留原有列。需要记录模型来源时使用新接口：

```python
from groupy.api import list_models, predict_many_smiles, predict_smiles

print(list_models())
print(predict_smiles("CCO", model="mg-stepwise")["Tb/K"])
rows = predict_many_smiles(["CCO", "invalid", "Cc1ccc2ccc3ccccc3c2c1"],
                           model="mg-simultaneous", extended=True)
assert "error" in rows[1]
assert rows[2]["Tb/K"] == 619.089
```

每条记录附加 `sample_id`（从 0 开始的原始输入位置）、`model_id`、`model_version`、`fingerprint_version`。MG 记录中的模型版本为 Groupy 版本，拟合方式由 ID 区分。MG 的缺参、无效输入和置信区间限制见 [GC_AUDIT.md](GC_AUDIT.md)。`extended` 和燃烧性检查只适用于 MG。

## MG 适用域提示

仅内置 MG 模型附加以下字段。详见[状态表和图示](USER_MANUAL_zh.md#mg-status)。

- `prediction_status`：按 `error`、`unavailable`、`review`、`partial`、`no_flags` 的优先级汇总。覆盖检查针对 11 项基础 MG 性质及本次所选拟合支持的扩展性质，不包括质量、派生列和置信区间。
- `domain_warning`：无碳、非零净电荷、自由基结构的复核说明。空字符串只表示没有触发这三项检查。
- `property_notes`：输出列名到说明的字典，CSV 单元格中为 JSON。可解释缺参、公式无定义、选项跳过、上下游依赖、协方差不足及可疑估计。已有值也可能需要复核，例如温度顺序异常、负的溶解度参数、AiT 超出论文绘图范围或关闭烃类筛选后产生的非烃类燃烧相关估计。

整行失败时先读 `error`，再读结构提示。批处理时按实际需要的性质和该列原因筛选，不能把 `partial` 直接当作整行无效。自定义模型不能占用这三个字段，Groupy 也不会将 MG 的检查结果用于自定义模型。

## 接入指纹模型

下面的函数接收已经训练并由调用方准备好的模型对象。它假设模型接收 424 列的二维数组，返回一维、已换算到 K 的正常沸点预测。仅在这些假设与训练脚本一致时使用；不提供或自动加载任何权重。

```python
from groupy.prediction import BatchModel, ModelRegistry

def register_tb(registry, trained_pipeline, *, version, fingerprint_version):
    def infer(batch):
        values = trained_pipeline.predict([sample.features for sample in batch])
        return [{"sample_id": sample.sample_id, "Tb/K": float(value)}
                for sample, value in zip(batch, values, strict=True)]

    registry.register(BatchModel(
        model_id="lab-tb", name="Lab Tb", version=version,
        outputs=("Tb/K",), fingerprint_version=fingerprint_version, predict_batch=infer,
    ))
```

在同一个 Python 进程中创建 `registry = ModelRegistry()`，调用上面的函数，然后用
`predict_smiles("CCO", model="lab-tb", registry=registry)` 预测。不要根据列数猜测版本：

- `current` 为本次修订后的组号与计数规则，`legacy` 为旧 Groupy 3.0.0。特征顺序是 `f_001..220`、`s_001..130`、`t_001..074`。两者都按严格模式拒绝未分配原子。与直接调用非严格旧指纹生成器不同，模型不会收到带有 `f_218` 的行。
- 如果训练时做过列筛选、标准化或目标变换，须由训练时的流水线或回调执行相同预处理和逆变换。记录训练时的 Groupy、RDKit 和模型版本。模型的 `version` 应标识本次使用的权重及预处理版本。

## 接入图模型

图模型传入 `build_graph`，不传 `fingerprint_version`。Groupy 交给它一个经过 SMILES 解析的 RDKit 分子，不执行基团匹配。下面的 `to_graph` 和 `infer_graphs` 由模型作者提供：

```python
def register_graph(registry, to_graph, infer_graphs, version):
    registry.register(BatchModel(
        model_id="lab-graph", name="Lab graph", version=version,
        outputs=("Tb/K", "Tc/K"), build_graph=to_graph, predict_batch=infer_graphs,
    ))
```

图的节点、边、方向、显式氢、立体化学和可能的坐标处理必须与训练一致。模型负责图批处理、设备、推理模式和将张量转换为普通数值。图模型的 `fingerprint_version` 为空。Groupy 核心不依赖 PyTorch 或 PyG。

## 批量与错误约定

- 一次调用对应一个模型。每个有效输入产生一个指纹或图。无效 SMILES、多组分、严格指纹失败或构图时的 `ValueError` 会在原位置留下带 `error` 的行，性质为空。全部无效时不调用推理函数。
- `predict_batch` 接收有效输入的 `list[Sample]`。每个 `sample.features` 为指纹或图，`sample.sample_id` 是过滤前的整数下标。例如 `["CCO", "", "CCO"]` 传入的 ID 为 0、2。每个返回字典必须包含该 `sample_id` 和 `outputs` 指定的全部性质，性质值只能是有限实数或 `None`。
- 回调可以乱序返回，Groupy 按 ID 放回原位。上例假设流水线不重排样本。若用图加载器分批、排序，须让 ID 随图一起流转，不能按返回顺序重新编号，也不能按 SMILES 去重。回调错误标记了两个合法 ID 时，框架无法识别，仍需用训练时的参考批次逐行验收。
- ID 重复、缺失、越界、属于被拒绝的行，或字段不符、非有限数值、推理代码异常等会使本批失败，不会静默换用另一套模型。

## 应用入口与验收

注册只在显式传入的清单中生效，不修改全局默认行为或其他进程。可用
`groupy.gui.main(registry=registry)` 启动带有自有模型的 GUI，或在自定义启动脚本中调用
`groupy.cli.main(registry=registry)`。标准命令和现有 EXE 不会自动扫描模型文件。GUI 的模型回调在工作线程中执行，不能直接修改界面。

发布真实模型前请准备训练时的特征生成或构图函数、权重与预处理、输出单位、适用域、依赖版本以及若干原始推理参考值。先比较输入特征，再比较数值和误差容限，最后测试离线 Windows 打包。仓库测试只验证接口行为，不代表实际模型精度。
