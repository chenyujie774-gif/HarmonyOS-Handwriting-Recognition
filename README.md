# HarmonyOS-Handwriting-Recognition
基于深度学习与 MindSpore Lite 的鸿蒙端手写汉字识别系统

## 使用方式

拍照或从相册选择图片，在设备上识别手写汉字。结果页显示识别耗时、置信度和前五个候选字。点选候选字可以纠正单个字符。

| 输入 | 处理方式 |
| --- | --- |
| 单字 | 使用覆盖 3,755 类汉字的 MindSpore Lite 模型推理 |
| 同行或同列的 2–12 个字 | 判断排列方向，分割字符，逐字识别后按阅读顺序拼接 |
| 灰色纸面或阴影 | 检测背景异常，按局部对比度提取笔迹并过滤边缘噪声 |

## 本地运行

1. 在 DevEco Studio 中打开包含根目录 build-profile.json5 的工程，安装匹配的 HarmonyOS SDK 并同步依赖。
2. 确认 `entry/src/main/resources/rawfile/model.ms` 已下载，按本机环境配置应用签名。
3. 选择 entry 模块，在设备上运行。首次体验可从相册选择一张字迹清晰、字符间有留白的图片。

## 代码导读

- [ArkTS 交互页面](entry/src/main/ets/pages/Index.ets)负责图片输入、识别状态和候选字纠错。
- [识别服务](entry/src/main/ets/services/RecognitionService.ets)连接应用页面和推理模块。
- [多字分割](MULTI_CHARACTER_INNOVATION_GUIDE.md)、[灰底处理](GRAY_BACKGROUND_FIX_GUIDE.md)与[预处理对齐](ACCURACY_INNOVATION_GUIDE.md)记录算法设计和样例分析。

多字模式面向单行或单列书写。笔画粘连、复杂排版可能影响切分效果。样例分析仅反映对应图片的处理结果。
