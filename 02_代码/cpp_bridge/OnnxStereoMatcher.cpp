#include "OnnxStereoMatcher.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

OnnxStereoMatcher::OnnxStereoMatcher() = default;
OnnxStereoMatcher::~OnnxStereoMatcher() = default;

void OnnxStereoMatcher::configure(const DepthConfig& config) {
    m_config = config;
    m_configured = false;

    try {
        m_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "PolarStereoMicro");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef USE_ORT_CUDA
        if (m_config.useCudaIfAvailable) {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = 0;
            opts.AppendExecutionProvider_CUDA(cuda_opts);
        }
#endif

#ifdef _WIN32
        const std::wstring wpath(m_config.onnxModelPath.begin(), m_config.onnxModelPath.end());
        m_session = std::make_unique<Ort::Session>(*m_env, wpath.c_str(), opts);
#else
        m_session = std::make_unique<Ort::Session>(*m_env, m_config.onnxModelPath.c_str(), opts);
#endif
        m_configured = true;
    } catch (...) {
        m_session.reset();
        m_configured = false;
    }
}

bool OnnxStereoMatcher::compute(const cv::Mat& leftBGR,
                                const cv::Mat& rightBGR,
                                cv::Mat& depthColorOut,
                                cv::Mat& disparityOut,
                                double& validRatio) {
    cv::Mat confDummy;
    QualityAlertCode alertDummy = QualityAlertCode::Normal;
    return computeWithConfidence(leftBGR, rightBGR, depthColorOut, disparityOut, confDummy, validRatio, alertDummy);
}

bool OnnxStereoMatcher::computeWithConfidence(const cv::Mat& leftBGR,
                                              const cv::Mat& rightBGR,
                                              cv::Mat& depthColorOut,
                                              cv::Mat& disparityOut,
                                              cv::Mat& confidenceOut,
                                              double& validRatio,
                                              QualityAlertCode& alertCode) {
    validRatio = 0.0;
    alertCode = QualityAlertCode::Normal;
    if (!m_configured || !m_session) return false;
    if (leftBGR.empty() || rightBGR.empty() || leftBGR.size() != rightBGR.size()) return false;

    const cv::Mat& lSrc = m_config.swapLR ? rightBGR : leftBGR;
    const cv::Mat& rSrc = m_config.swapLR ? leftBGR : rightBGR;

    // 快捷预检：全暗 / 过曝拦截（与上位机质量门策略互补）
    const cv::Scalar meanL = cv::mean(lSrc);
    const double lum = 0.114 * meanL[0] + 0.587 * meanL[1] + 0.299 * meanL[2];
    if (lum < 48.0) {
        alertCode = QualityAlertCode::DarkUnderexposed;
    } else if (lum > 235.0) {
        alertCode = QualityAlertCode::Overexposed;
    }

    cv::Mat lScaled, rScaled;
    const double scale = std::clamp(m_config.scale, 0.15, 1.0);
    cv::resize(lSrc, lScaled, cv::Size(), scale, scale, cv::INTER_AREA);
    cv::resize(rSrc, rScaled, cv::Size(), scale, scale, cv::INTER_AREA);

    // Pad 到 16 的倍数（与 Python 端 infer_padded 严格一致）
    const int origH = lScaled.rows;
    const int origW = lScaled.cols;
    const int padH = (16 - origH % 16) % 16;
    const int padW = (16 - origW % 16) % 16;
    cv::Mat lPad, rPad;
    cv::copyMakeBorder(lScaled, lPad, 0, padH, 0, padW, cv::BORDER_REPLICATE);
    cv::copyMakeBorder(rScaled, rPad, 0, padH, 0, padW, cv::BORDER_REPLICATE);

    cv::Mat lRGB, rRGB;
    cv::cvtColor(lPad, lRGB, cv::COLOR_BGR2RGB);
    cv::cvtColor(rPad, rRGB, cv::COLOR_BGR2RGB);
    lRGB.convertTo(lRGB, CV_32F, 1.0 / 255.0);
    rRGB.convertTo(rRGB, CV_32F, 1.0 / 255.0);

    const int H = lRGB.rows;
    const int W = lRGB.cols;
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<float> bufL(3 * plane), bufR(3 * plane);
    std::vector<cv::Mat> chL(3), chR(3);
    for (int c = 0; c < 3; ++c) {
        chL[c] = cv::Mat(H, W, CV_32F, bufL.data() + c * plane);
        chR[c] = cv::Mat(H, W, CV_32F, bufR.data() + c * plane);
    }
    cv::split(lRGB, chL);
    cv::split(rRGB, chR);

    const std::array<int64_t, 4> shape{1, 3, H, W};
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<Ort::Value, 2> inputs{
        Ort::Value::CreateTensor<float>(memInfo, bufL.data(), bufL.size(), shape.data(), shape.size()),
        Ort::Value::CreateTensor<float>(memInfo, bufR.data(), bufR.size(), shape.data(), shape.size()),
    };

    const char* inNames[] = {"left", "right"};
    const char* outNames[] = {"disparity", "uncertainty"};
    auto outputs = m_session->Run(Ort::RunOptions{nullptr}, inNames, inputs.data(), 2, outNames, 2);

    float* dispPtr = outputs[0].GetTensorMutableData<float>();
    float* uncPtr = outputs[1].GetTensorMutableData<float>();

    cv::Mat dispFull(H, W, CV_32F, dispPtr);
    cv::Mat uncFull(H, W, CV_32F, uncPtr);
    const cv::Rect roi(0, 0, origW, origH);
    disparityOut = dispFull(roi).clone();

    cv::Mat conf(origH, origW, CV_32F);
    int validCount = 0;
    for (int y = 0; y < origH; ++y) {
        const float* uRow = uncFull.ptr<float>(y);
        float* cRow = conf.ptr<float>(y);
        for (int x = 0; x < origW; ++x) {
            const float cVal = std::exp(-std::max(0.0f, uRow[x] * 0.45f));
            cRow[x] = cVal;
            if (cVal >= static_cast<float>(m_config.confThreshold)) ++validCount;
        }
    }
    confidenceOut = conf;
    validRatio = static_cast<double>(validCount) / static_cast<double>(origH * origW);
    if (alertCode == QualityAlertCode::Normal && validRatio < 0.20) {
        alertCode = QualityAlertCode::LowConfidence;
    }

    // 伪彩相对视差可视化（TURBO 色阶）
    double minVal = 0.0, maxVal = 64.0;
    cv::minMaxLoc(disparityOut, &minVal, &maxVal);
    cv::Mat disp8;
    disparityOut.convertTo(disp8, CV_8U, 255.0 / std::max(1e-3, maxVal - minVal),
                           -minVal * 255.0 / std::max(1e-3, maxVal - minVal));
    cv::applyColorMap(disp8, depthColorOut, cv::COLORMAP_TURBO);
    return true;
}
