AFP-MetaStack：测试集1历史结果重放

本版本提供测试集1的预计算110维模型输入、保存的XGBoost模型和测试脚本。
在阈值0.5下，已核验正确分类1708/1757条，ACC为97.21%。

运行（已在Python 3.11环境验证）：
  python -m pip install -r requirements-replay.txt
  python reproduce_test1.py

data/test_set/：800条AFP、957条非AFP。
features/test_set1.npz：唯一的特征文件，包含归档模型输入、标签及序列编号。
reference/test_set1/：样本索引、来源记录和数值核验资料；列定义也汇总在README.md中。
trained/test1_xgboost.json：保存的XGBoost模型。
results/test_set1/：运行后生成逐样本预测和指标。

本版本仅提供测试入口reproduce_test1.py，不提供训练脚本或特征提取脚本。
该入口直接运行模型预测，使用requirements-replay.txt中的轻量依赖，不需要下载编码器或配置训练环境。
训练集及测试集2的数据和特征不包含在本版本中。

复现范围：本版本重放历史输入与模型产生的数值结果。历史GO/PPI块按训练集共用的原始样本编号取行，与后来按测试序列对齐的修正版不同。重放97.21%不等于已验证修正后输入的性能。详见reference/test_set1/provenance.json。
