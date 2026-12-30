# QYXM 扩展实验

Windows PowerShell 在仓库目录执行，沿用已有 .venv。先保留本机合适的 PyTorch CUDA 版本。需要 GPU 时请先按 https://pytorch.org/get-started/locally/ 安装匹配的 PyTorch，再安装其余包。

~~~powershell
git pull origin main
.\.venv\Scripts\python.exe -m pip install -r requirements-extended.txt
.\.venv\Scripts\python.exe extended.py --quick --extended-only
~~~

正式运行直接在 PyCharm 右键运行 extended.py，不传参数。原有脚本保留。数据继续使用 data/clinical.xlsx 的 blood_drug_Z 工作表，原始 21 项与 改善ΔBCVA。保留原始视力列也不会被选入。每人一条，缺失、重复 patient_id 或常数特征停止；没有编号时假定每行独立，需人工确认。暂不接收多节点长表。公开仓库请勿上传数据、日志、模型或结果。

## 执行顺序

1. 默认先运行 association.py，包括距离相关、KNN 互信息、OLS、EBM、分类及回归；覆盖原 results/association.xlsx 和 single.csv，请先关闭文件。--extended-only 跳过此步。
2. 新增结果在 results/extended_时间戳/。快速模式仅一轮五折、每变量置换一次、HSIC 99 次置换和 50 次重采样，仅供检查流程。正式模式使用五轮五折、每列五次置换、HSIC 4999 次置换和 1000 次重采样。--quick 不改变旧程序。
3. 每次运行检查 status.csv。可选包缺失、版本不兼容等会记入 errors.log，其他实验继续，失败不等于零贡献。checkpoint.csv 保存已结束模型，非自动断点续跑。默认结果 extended.xlsx。数据和输出均在本地。

## 解读

- HSIC_Xi_RDC：连续指标高斯核，标称变量相等核，归一化中心核对齐。主带宽为非零距离中位数，另测半倍和两倍。仅主带宽对21项置换检验作 BH 校正。bootstrap 百分位用于描述波动，不用是否包含零判定独立性。Xi 仅有序数值项，随机破并列；RDC5 是低秩随机正弦投影版本。二者探索性使用。
- CMI：分类条件分层后按人数加权的互信息，k=3、5，样本过少的组合不估计。KCI 是对应探索性核检验，原始 P 未作多重校正。MIC_e 仅连续变量。
- Single_curves：单变量 EBM 和四种固定核高斯过程，在观测点上的样本内拟合。latent_sd 是给定固定核和噪声假设的潜函数标准差。
- GA2M_pairs：仅年龄与眼底、DM 与眼底、DM 与血糖。GA2M_PDP_ALE：部分依赖及连续变量累积局部效应。Cat_SHAP：首列为平均绝对 SHAP，其余为绝对交互项均值，独热列先依原变量求和。曲线与 SHAP 均基于全样本拟合。
- GB_LOFO：删除该变量重训后的折外 MAE 增量，每列为一轮。Delta_MAE 和 Rank：所有成功模型在相同测试折置换原始变量，贡献按误差增量排序，无关联方向。Reliability 为真实标签和随机打乱结局的折外表现。负对照不构成 P 值。Runs 可查每轮。核模型、神经网络使用训练折标准化；树模型类别采用独热表示，EBM 原生标称类别。GAM 为独热后惩罚样条。TinyFT 是轻量特征 Transformer，KAN 和 NAM 是本项目小型实现。神经网络 80 轮固定预算，未做超参搜索，CUDA 可用时自选，树和核模型默认 CPU。
- ROC 分类对照仍在原脚本。解释优先看单因素和曲线稳定性，不能以算法投票取代临床验证。未调整术前视力，存在改善空间差异。请复核原血药浓度、眼底检查时间及独立患者编号。

## 额外可选组件

MIC_e 需 minepy；BART 需 bartpy.sklearnmodel；这些旧包可能不支持当前 Python 和 NumPy，未强制安装。TabPFN 需另安装 tabpfn 并设置 QYXM_WEIGHTS 为可信本地回归权重的完整路径，权重请放在仓库之外。请遵守权重许可和医院数据政策。无权重自动跳过，不调用在线推理。使用新环境时请在本地先核对 status.csv。
