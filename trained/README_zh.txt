测试集1模型重放文件

- test1_xgboost.json：原运行保存的第二级XGBoost模型，原生JSON格式。
- test1_configuration.json：选定超参数、110维输入及已标准化状态。

使用仓库根目录的reproduce_test1.py运行预测。
本版本不包含第一级编码器或MLP检查点，不重新进行第一级预测或训练。
