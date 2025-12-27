# Grounding-DINO on NVIDIA Triton Server (GPU)

一键将 [Grounding-DINO](https://github.com/IDEA-Research/GroundingDINO) 部署为 **Triton Inference Server** 在线服务，支持 **ONNX → TensorRT** 自动加速，开箱即用。

---

## 🚀 10 分钟上手

| 步骤 | 命令 |
|----|------|
| **1. 拉取镜像** | `docker pull nvcr.io/nvidia/tritonserver:24.01-py3` |
| **2. 启动容器**（20 GB 共享内存 + GPU） | `docker run -it --gpus=1 --net=host --ipc=host --shm-size=20G -v /home/featurize/work:/home/my nvcr.io/nvidia/tritonserver:24.01-py3` |
| **3. 准备导出环境** | 容器内 `git clone https://github.com/wenyi5608/GroundingDINO && cd GroundingDINO` |
| **4. 导出 ONNX** | `python demo/export_openvino.py` 得到 `model.onnx` |
| **5. 修改路径** | 编辑 `init_vlm_server.py`：`ONNX_PATH = "/home/my/GroundingDINO/model.onnx"` `CUDA_HOME = "/usr/local/cuda"` `TENSORRT_DIR = "/usr/lib/x86_64-linux-gnu"` |
| **6. 安装依赖** | `pip install "tritonclient[all]==2.50.0" "cuda-python==12.6" --extra-index-url https://pypi.nvidia.com` `pip install protobuf==4.25.5` |
| **7. 启动服务** | `python3 init_vlm_server.py` |
| **8. 测试推理** | `python3 core_client/vlm_client.py` |

---


---

## ✅ 环境要求

| 组件 | 已验证版本 | 说明 |
|----|------------|------|
| Triton Server | 24.01-py3 | NVIDIA NGC 镜像 |
| CUDA | 12.x | 镜像内置 |
| TensorRT | 8.6 | 镜像内置 |
| Python | 3.10 | 镜像默认 |

---

## 🔧 自定义权重

1. 下载官方 `.pth` 权重  
2. 在同一容器内重新运行 `export_openvino.py`  
3. 更新 `init_vlm_server.py` 中的 `ONNX_PATH`  
4. 重新执行 `python3 init_vlm_server.py`（TensorRT 引擎会自动重新生成）

🤝 致谢
ONNX 导出脚本来自 [wenyi5608/GroundingDINO。](https://github.com/wenyi5608/GroundingDINO)
