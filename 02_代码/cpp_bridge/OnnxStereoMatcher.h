#pragma once
/**
 * @file OnnxStereoMatcher.h
 * @brief 与大创上位机 SingleCamPro/StereoMatcher.h 严格签名兼容的 ONNX Runtime 推理桥接类。
 *
 * 状态说明：接口签名与原工程 `configure` / `compute` 完全一致，
 * 并提供输出异方差置信度掩码与异常帧告警码的扩展重载；
 * 本机暂未安装 Qt / Pylon SDK 编译链，待实验室上位机编译环境联调验证。
 */

#include <memory>
#include <string>

#include <opencv2/core.hpp>

namespace Ort {
struct Env;
struct Session;
struct SessionOptions;
} // namespace Ort

struct DepthConfig {
    int minDisparity = 0;
    int numDisparities = 64;
    int blockSize = 5;
    double scale = 0.5;
    bool swapLR = false;
    // PolarStereo-MicroNet 扩展参数（保持默认即可兼容旧配置）
    std::string onnxModelPath = "polarstereo_micro.onnx";
    int gratingPeriodUm = 72;   // 110 / 73(72.6) / 57(56.9)
    double confThreshold = 0.25; // 置信度 c = exp(-b) 低阈值过滤
    bool useCudaIfAvailable = true;
};

enum class QualityAlertCode : int {
    Normal = 0,
    DarkUnderexposed = 1,
    Overexposed = 2,
    SevereDefocus = 3,
    LowConfidence = 4
};

class OnnxStereoMatcher {
public:
    OnnxStereoMatcher();
    ~OnnxStereoMatcher();

    /// 与原 SingleCamPro/StereoMatcher::configure 签名保持一致
    void configure(const DepthConfig& config);

    /// 与原 SingleCamPro/StereoMatcher::compute 签名保持完全一致（零侵入替换）
    bool compute(const cv::Mat& leftBGR,
                 const cv::Mat& rightBGR,
                 cv::Mat& depthColorOut,
                 cv::Mat& disparityOut,
                 double& validRatio);

    /// 扩展接口：同步输出像素级置信度图（CV_32F, [0,1]）与简易质量告警码
    bool computeWithConfidence(const cv::Mat& leftBGR,
                               const cv::Mat& rightBGR,
                               cv::Mat& depthColorOut,
                               cv::Mat& disparityOut,
                               cv::Mat& confidenceOut,
                               double& validRatio,
                               QualityAlertCode& alertCode);

    bool isReady() const { return m_configured; }

private:
    bool m_configured = false;
    DepthConfig m_config;
    std::unique_ptr<Ort::Env> m_env;
    std::unique_ptr<Ort::Session> m_session;
};
