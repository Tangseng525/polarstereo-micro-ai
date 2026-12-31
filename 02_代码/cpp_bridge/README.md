# SingleCamPro C++ ONNX 桥接接口

本目录提供与大创上位机 `SingleCamPro/StereoMatcher.h` 签名完全兼容的 `OnnxStereoMatcher` 桥接实现，用于将本作业训练导出的 `polarstereo_micro.onnx` 无缝接入现有采集软件。

## 接口说明

- `configure(const DepthConfig& config)`：加载 ONNX Runtime 会话（支持 CPU / CUDA Execution Provider），读取光栅档位与置信度阈值参数。
- `compute(leftBGR, rightBGR, depthColorOut, disparityOut, validRatio)`：与原 `StereoMatcher::compute` 签名完全一致，可直接零侵入替换 `DepthWorker` 内部调用。
- `computeWithConfidence(...)`：扩展重载，同步输出像素级置信度图 `confidenceOut`（`CV_32F, [0,1]`）与帧质量告警码 `QualityAlertCode`。

## 验证边界声明

当前开发机未安装完整 Qt / Pylon SDK 上位机编译链，因此本 C++ 桥接代码交付为**接口规范对齐实现，待实验室上位机环境完成编译与联调验收**。
