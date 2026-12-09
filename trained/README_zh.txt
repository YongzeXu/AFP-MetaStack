测试集共用的模型文件

- meta_xgboost.json：原运行保存的第二级XGBoost模型，原生JSON格式，由两个测试集共用。
- meta_configuration.json：编码器、一级分类器、训练参数、特征预处理、样本加权、XGBoost及测试设置。

运行仓库根目录的test.py；默认测试两组，可用--dataset test1或--dataset test2单独选择。
本版本不包含第一级编码器或MLP检查点，不重新进行第一级预测或训练。
