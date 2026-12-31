# CROPGRO-Cotton 双位置质量守恒残差修正（DPRC）

[English](README.md) · [田间数据](data/field/) · [数据字典](data/README.md) · [逐日分配计算](model/README.md) · [统计图说明](plotting/README.md)

本仓库对应新疆昌吉华兴农场 2023—2026 年棉花试验的 Refit22 分析。四年共 22 个处理—年份组合，包含 121 对叶、茎干重观测和 22 条籽棉产量记录。2026 年根干重检验另按 14 个品种—处理组合、每个组合 5 期整理。其中 7 个组合与跨年评价组重叠，根干重未参与拟合。

## 如何使用

在解压后的仓库根目录打开终端，使用 Python 3.10 或更高版本。前两个命令只依赖 Python 标准库。

```sh
python -B verify.py
python -B analysis/recompute.py
```

第一个命令检查发布文件、田间数据配对和模型计算。第二个命令根据存档预测重算 13 张结果表，写入 `outputs/`。四年综合误差 Mean3 应依次为 CROPGRO 41.17%、SPE 37.87%、DPRC-Rule 37.52%、DPRC-Net 37.18%。

如需绘图和校验拟合过程，可在独立的 Python 环境中执行以下命令。

```sh
python -m pip install -r requirements.txt
python -B calibration/verify.py
python -B plotting/render.py
```

正文图 4—10 和附图 S1—S3 输出至 `outputs/figures/`。安装字体和软件版本可能影响版式。外部回归模型的重拟合需另配环境，详见[环境与复测说明](external/README.md)。

## 使用数据时注意

- 田间文件中的干重和产量均按 kg ha⁻¹ 记录。2026 年根系检验表按日期重复列出同一处理的产量，每个处理只计一次。空白表示缺失或不适用。
- 四折留一年评价针对修正方案的拟合。共同基线的品种参数沿用此前基于 2023 年 CK、2024 年 M1 和 2025 年 CK 的校准。
- 2024 年末次干重按 8 月 20 日配对，另保留按 8 月 2 日配对及剔除该期的敏感性结果。2026 年末次逐株根重记录中部分数值与同期地上部干重的固定比例吻合，附表 S8 同时给出前四期检验结果。
- 仓库提供处理后的观测数据、模拟输出、分配模型、拟合程序和统计分析代码。逐日分配量和生长收支来自模拟。完整的耦合模型从头训练还需要带相应接口的作物模拟器、气象土壤输入和仿真预训练库。原始工作簿、个人信息、测产报告和第三方软件均未随包分发。

## 引用和许可

引用本研究的 Refit22 数据和代码时，请注明作者张宪壮（新疆大学）及所用版本 [v1.0.0](https://github.com/FlowerFlyDancing/DPRC-CROPGRO-Cotton/releases/tag/v1.0.0)。论文中请引用该版本的 DOI [10.5281/zenodo.25824974](https://doi.org/10.5281/zenodo.25824974)。英文引用信息见 [CITATION.cff](CITATION.cff)。

Python 代码采用 [MIT 许可证](LICENSE)。处理后的数据、模拟结果、模型参数文件和说明文档采用 [CC BY 4.0 许可协议](https://creativecommons.org/licenses/by/4.0/)。各类文件的适用范围见 [LICENSES.md](LICENSES.md)。
