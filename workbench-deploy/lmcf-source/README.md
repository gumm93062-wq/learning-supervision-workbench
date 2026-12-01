# LMCF-Net 视线估计复现

以何飞论文第 4 章和第 5.2.2 节为依据。输入单帧 448×448 全脸图像，输出偏航角与俯仰角。Gaze360 的 `train` 用于训练，`val` 用于选择最低平均夹角误差的权重。训练完成后，用同一权重评估 MPIIFaceGaze，并额外报告 Gaze360 `test` 的同域结果。论文表 5-6 的 3.05° 没有标明是这一跨数据集协议下的结果，不能作为本实验的复现目标。

## 训练平台入口

在有 CUDA 版 PyTorch 的平台环境中安装依赖，挂载两套数据目录，并替换下列示例路径。

```bash
python -m pip install -r requirements.txt
python -u run.py pipeline --gaze360 /data/Gaze360 --mpii /data/MPIIFaceGaze --output /runs/lmcf-gaze360-mpii
```

默认训练 100 轮，批大小 32，Adam 学习率及权重衰减均为 `1e-5`，`beta1=0.9`。如显存不足，可用 `--batch-size 8 --accumulate 4 --eval-batch-size 8`，每次更新通常处理 32 张图像，批归一化仍按每个小批次计算。支持 BF16 的 GPU 可加 `--amp`。加 `--resume` 可从同一输出目录的 `last.pt` 恢复，请沿用原训练参数。已生成权重时，也可以单独执行评估。

```bash
python -u run.py evaluate --checkpoint /runs/lmcf-gaze360-mpii/best.pt --mpii /data/MPIIFaceGaze --output /runs/lmcf-gaze360-mpii
```

`history.json` 记录各轮训练损失和 Gaze360 验证误差。`metrics.json` 记录样本数、全样本平均三维夹角误差（度）、受试者等权均值及分人结果。带 `--limit` 的输出仅用于流程核验。

## 数据和实现约定

- Gaze360 使用已有 `Image/{train,val,test}/Face` 裁剪图和 `Label/{train,val,test}.label`。用 `3DGaze` 转为角度，与本地标签中的 `2DGaze` 核对一致。
- MPIIFaceGaze 支持直接包含 `p00` 至 `p14` 的目录，以及外层多一层 `MPIIFaceGaze` 的目录。逐个使用本地 `pxx.txt` 的已标注帧，依据六个眼角及嘴角标记裁剪全脸，保留原相机轴向。真实方向按数据说明由视点减去人脸中心得出。 [MPIIFaceGaze 数据说明](https://www.collaborative-ai.org/research/datasets/MPIIFaceGaze/)
- 按图 4-3 至图 4-6 实现 16 个空间块、每块两层深度可分离卷积、四组级联残差，以及按式 (4-12) 做加法的 SEAB。骨干采用 ResNet-50 的 `(3, 4, 6, 3)` 阶段深度，按表 5-8 的 `26W × 4s` 设置四组通道。参考 Res2Net 的宽度计算方式，四个阶段的每组通道数分别为 26、52、104 和 208。本实现使用每块独立卷积，并将局部拼接结果与全局池化分支相加。 [Res2Net 作者实现](https://github.com/Res2Net/Res2Net-PretrainedModels/blob/master/res2net.py)
- MCHR 实现 4、16、36、90、180 档，采用表 5-9 的 Gaze360 分类权重 `(5,4,3,2,0)`，用激活分支平均后的归一化角度 MSE 做回归，取 90 档分支的 Softmax 期望作为输出。分箱范围分别为偏航 `[-180°,180°]`、俯仰 `[-90°,90°]`。论文未给出精确的跨分支解码、增强范围及 MPIIFaceGaze 跨域预处理流程，上述约定用于固定本次协议。增强为水平翻转（同步改变偏航符号）、亮度和对比度扰动，输入按 ImageNet 统计量标准化。
