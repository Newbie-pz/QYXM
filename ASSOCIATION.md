# 视力改善量的探索性关联分析

在 Windows PyCharm 项目终端运行

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-association.txt
~~~

将原表放入 data/clinical.xlsx，工作表名 blood_drug_Z。右键运行 association.py。关闭同名 Excel 后再运行，结果写入 results/association.xlsx。仅在本地保存，不上传。原 run.bat 仍运行旧分析。

以 改善ΔBCVA 为连续结局，补充分类严格使用 >0.5。按列名读取 21 项，不读取术前、术后视力或效果列作为特征。每人一行，有 patient_id 时校验唯一性。未填编号时须自行核实独立性。数值缺失会停止。不能直接输入四次随访长表。

|工作表|解读|
|---|---|
|Single|对每项做距离相关，名义变量用类别是否相同定义距离。4999 次打乱结局，21 项置换 P 值经 BH 校正。互信息用 k=3、5、7，取 5 个随机种子的平均，单位 nat，仅供探索。两种指标均无方向。|
|Groups|分组的实际平均与中位改善量，连续指标按样本分位数分组，非临床切点。|
|OLS_one、OLS_joint|单因素和全部变量线性对照，HC3 标准误和点态 95% 区间，分类变量以最小编码为参照。joint 的 q_terms 针对全部非截距系数，非整体变量检验。关注共线性。|
|EBM_importance、EBM_runs|加性 EBM 在测试折的平均绝对项贡献，连续模型单位 logMAR，二分类为对数优势，不能直接混排。SD 为 5 轮之间的波动。|
|EBM_curve|完整样本拟合的有符号贡献，用于画关系曲线，不能当作独立验证或因果效应。|
|CV、CV_runs|5次重复五折，连续模型比较 MAE 和 R²，分类比较 AUC 和 Brier。仅检查模型可靠性，未对测试集调参。|

样本有限，未拟合两两交互。请先确认眼底编码和时间、肌酐和血药浓度异常值。改善量包含术前值，未控制基线，禁止把关联解释为恢复能力或治疗效果。预先标准化的血药浓度需要用原始记录重新核实。
