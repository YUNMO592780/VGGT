# VGGT 阶段一
在 E:\cv4 打开 PowerShell。项目 .venv 复用本机 Anaconda 的 Python 3.13 和系统包，einops 从 offline 安装。基础测试已独立启动两次。

~~~powershell
.\.venv\Scripts\python.exe verify.py
~~~

outputs/gpu_check.json 记录合成图像卷积及单头注意力的输出形状、前向耗时和 PyTorch 峰值分配量。首轮含初始化开销。真实模型测试单独写入 outputs/vggt.json。

## 论文第 3 节及第 4.3 节

~~~mermaid
flowchart TD
  RGB[多视角 RGB] --> T[DINOv2 图像块特征和特殊 Token]
  T --> A[帧内注意力]
  A --> B[跨视图全局注意力]
  B -->|下一层| A
  B --> C[相机 Token 经相机头预测内外参]
  B --> D[图像特征经深度头预测深度和置信度]
  B --> E[图像特征经点图头预测三维坐标和置信度]
  C --> F[深度反投影]
  D --> F
  F --> G[统一坐标系下比较点云]
  E --> G
~~~

表 3 的 ETH3D Overall 误差为直接点图 0.709，深度加相机 0.677。后续使用同一批预测比较两条路径。

## 网络恢复后执行的步骤（待验证）

~~~powershell
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
git -C third_party/vggt rev-parse HEAD | Set-Content outputs/vggt_commit.txt
.\.venv\Scripts\python.exe -m pip install -e ./third_party/vggt
.\.venv\Scripts\python.exe -m pip install open3d
.\.venv\Scripts\python.exe -c "import open3d, vggt, torch; print(open3d.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe verify.py --images data/sample
~~~

将同一静态场景的重叠 JPG 或 PNG 按拍摄顺序以补零文件名放入 data/sample。至少两张，八张可测试全部档位。首次运行下载官方权重至 checkpoints，保存两视图预测 outputs/two_views.pt。重新启动后重复最后一条命令检查缓存与复现。若 3.13 缺少兼容轮子，使用 Python 3.11 单独建环境并安装 CUDA 版 PyTorch。当前 requirements.txt 仅记录已验证基础依赖。

## RTX 4060 Laptop 当前运行参数
默认只跑 2 帧，长边 336，主干 BF16，预测头 FP32，禁用跟踪。系统可用内存与空闲显存各需 6 GiB，PyTorch 分配器上限 80%。推理 OOM 或峰值预留达到 5800 MiB 后停止加帧。旧版 518 合成记录与新版测试分开解读。requirements.txt 记录当前核心包，huggingface-hub 的目标范围为 >=1.16.0,<2.0，兼顾 Gradio 与 Transformers 的版本约束，安装后用 python -m pip check 复核。
~~~powershell
.\.venv\Scripts\python.exe verify.py --images third_party/vggt/examples/kitchen/images --preflight --max-frames 8
.\.venv\Scripts\python.exe verify.py --images third_party/vggt/examples/kitchen/images --size 336 --max-frames 2
~~~
预检仅执行图片处理和 GPU 传输。正式运行需模型权重，首次双视图成功后再逐步将上限设为 4、6、8。统一分辨率比较各组。
