AFP-MetaStack 最小公开仓（仅主复现链路）

约 25 个文件：prepare + stacking 核心 Python、4 条 pipeline 脚本、3 个特征脚本。

环境：conda env create -f env/environment.yml → conda activate afp-metastack（详见 env/environment_setup.txt）

数据与权重：
  data/test_set/ ← 已提供正文测试集1（800条AFP、957条非AFP）
  data/train_set/、data/independent_set/ ← 完整流程所需的训练集、测试集2需另行准备
  features/  ← extract_esm2_saprot_token_bins.py 等生成
  trained/   ← prepare 与 stacking 写出

一键主流程：
  bash classifier_scripts/run_focal_lift_independent_pipeline.sh
