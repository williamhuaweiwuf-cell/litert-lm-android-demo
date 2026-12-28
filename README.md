# Android LiteRT-LM 端侧离线大模型 Demo（支持 SM8850 NPU / GPU / CPU）

基于 Google 官方 **LiteRT-LM**（`litertlm-android`）与高通 **QNN NPU 运行时**（`litert-npu-runtime-qualcomm` + `qnn-runtime`）构建的 Android 端侧离线大模型演示应用。已在高通骁龙 8 Elite Gen 5（**SM8850 / Hexagon HTP v81**）真机上实测跑通 NPU、GPU、CPU 三种后端切换。

## 核心特性
- **三后端一键切换**：支持在 **NPU（Hexagon HTP v81） / GPU（Adreno OpenCL） / CPU（XNNPACK）** 之间实时切换对比；
- **纯端侧离线运行**：支持开启飞行模式离线推理，零网络依赖；
- **实时性能指标**：展示模型加载耗时、首字延迟（TTFT）、每秒生成字数（字/秒）与总耗时；
- **体验优化**：对 Qwen3 自动附加 `/no_think` 关闭冗余思考链，支持 60ms 流式节流刷新及空响应自动重建会话兜底。

## 依赖版本（已验证匹配）
- `com.google.ai.edge.litertlm:litertlm-android:0.19.0`
- `com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0`
- `com.qualcomm.qti:qnn-runtime:2.53.0`（满足 LiteRT Qualcomm Dispatch 2.5.0 对 QNN ABI ≥ 2.42.0 的要求）

## 快速运行

### 1. 编译并安装 APK
```bash
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

### 2. 下载并推送端侧模型（模型文件体积较大，未随仓库提交）
- **SM8850 专属 NPU 模型**（Gemma 4 E2B，约 2.47 GB）：
  ```bash
  python3 download_npu_model.py
  adb push model/sm8850_npu_model.litertlm /data/local/tmp/sm8850_npu_model.litertlm
  adb shell "chmod 644 /data/local/tmp/sm8850_npu_model.litertlm && run-as com.demo.litertlm cp /data/local/tmp/sm8850_npu_model.litertlm files/sm8850_npu_model.litertlm && rm -f /data/local/tmp/sm8850_npu_model.litertlm"
  ```
- **通用 GPU / CPU 模型**（Qwen3-0.6B INT4，约 328 MB）：
  从 `https://huggingface.co/litert-community/Qwen3-0.6B` 下载 `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm`，以同样方式放入应用私有目录 `files/` 下即可。

## 硬件执行验证方法（NPU / GPU）
1. **内核硬件通道**：
   ```bash
   adb shell "run-as com.demo.litertlm ls -l /proc/\$(pidof com.demo.litertlm)/fd | grep -E 'cdsp|kgsl'"
   ```
   出现 `/dev/fastrpc-cdsp` 即确认已建立高通 Hexagon NPU FastRPC 硬件通道。
2. **加载的原生驱动库**：
   ```bash
   adb shell "run-as com.demo.litertlm cat /proc/\$(pidof com.demo.litertlm)/maps | grep -iE 'libQnnHtp|libLiteRtDispatch|libOpenCL' | awk '{print \$NF}' | sort -u"
   ```
3. **高通 NPU 核心温度监测**：读取 `/sys/class/thermal/thermal_zone*` 中 `nsphmx-0`（HMX 矩阵核心）与 `nsphvx-0`（HVX 向量核心）温度变化。

## License
本项目代码采用 [MIT License](LICENSE) 开源（模型权重遵循各自上游模型许可证，如 Apache-2.0）。
