# QYXM · 本地多因素回归

本仓库公开。只在本地处理获准使用的脱敏工作簿。不要提交数据、结果或病历。分析程序不联网，首次安装依赖需要网络。

## Windows 快速运行

1. 安装 64 位 Python 3.11，下载本仓库 ZIP 并解压，或使用 git clone。
2. 在 run.bat 同目录建立 data 文件夹，把工作簿副本命名为 clinical.xlsx 放入其中。保留原工作表名 blood_drug_Z 和字段名。请确认文件扩展名没有重复。
3. 双击 run.bat。启动器在本地建立 .venv 并安装依赖，成功后打开 results/analysis.xlsx。重跑前关闭 Excel 并备份旧结果，文件会被替换。

macOS / Linux 在仓库目录执行

~~~sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis.py
~~~

## 数据和方法

一行对应一只手术眼的一次手术。请加 patient_id 列，使用稳定的脱敏编号，同一人双眼用同一编号。没有此列时暂按每行独立处理，若存在重复患者则区间及验证结果不可靠。勿直接把多次复查作为多行输入。当前版本处理静态表。

结局 改善ΔBCVA 必须等于 pre_BCVA 减 post_BCVA，使用同一 logMAR 口径，需核对随访时点。post_BCVA 仅供校验。眼底须为术前可用信息。gender、DM、眼底 为 0/1，系数表示 1 相对 0 的调整后差异。缺失按所有入选变量共同完整病例处理。运行前核对缺失代码、单位与异常值。

- OLS 页为探索性多元线性回归。CORE 包含 pre_BCVA、age、gender、DM、眼底。FULL 增加 eGFR、Hb、移植至手术时间月。变量集在 analysis.py 顶部定义，不自动按 P 值筛选。连续变量系数为每增加原始单位的调整差异。独立样本采用 HC3，重复编号采用患者聚类稳健标准误。95% 区间和双侧 P 值未经多重校正，不作因果解释。
- CV_mean 和 CV_runs 为重复 5 次的分组五折验证，各次合并折外预测计算 MAE、RMSE、R²，再取平均。Ridge 和 Elastic Net 在内层分组三折选择正则强度，标准化限于训练折。树模型固定参数。pre_only、clinical、full 分别对应仅术前视力、CORE、FULL。比较同一批病例。模型选择后仍需独立验证。
- audit 和 missing 用于核对有效例数、分组及缺失。文件中仅导出汇总数据。

探索性研究使用。术前视力参与改善量计算，高 R² 不等于其他因素有增量价值。正式研究请事先确定协变量并核实编码及观察单位。
