# FP8 量化权重保存到本地磁盘使用指南

## 重要说明

**您的表达"sglang 不支持将量化好的 fp8 权重保存回本地"是错误的。**

SGLang **已经完整支持**将 FP8 量化后的权重保存到本地磁盘，提供了两种主要方法：

---

## 方法一：使用 ShardedStateLoader（推荐用于原生 FP8 量化）

这是保存原生 FP8 量化权重的标准方法，适用于 `--quantization fp8` 场景。

### 步骤 1: 加载模型并进行 FP8 量化，然后保存

```bash
python examples/runtime/engine/save_sharded_state.py \
    --model-path /path/to/original/bf16/model \
    --quantization fp8 \
    --tensor-parallel-size 1 \
    --output /path/to/save/fp8/quantized/model
```

**关键参数说明：**
- `--model-path`: 原始 bfloat16/float16 模型路径
- `--quantization fp8`: 启用原生 FP8 量化（在线量化）
- `--tensor-parallel-size`: 张量并行大小（根据 GPU 数量设置）
- `--output`: 量化后模型的保存路径

### 步骤 2: 加载保存的 FP8 量化模型

```bash
python -m sglang.launch_server \
    --model-path /path/to/save/fp8/quantized/model \
    --load-format sharded_state \
    --quantization fp8 \
    --tensor-parallel-size 1
```

或在 Python 中使用 Engine API：

```python
import sglang as sgl

llm = sgl.Engine(
    model_path='/path/to/save/fp8/quantized/model',
    load_format='sharded_state',
    quantization='fp8',
    tensor_parallel_size=1,
)
```

### 核心实现代码位置

- **保存功能**: `/workspace/python/sglang/srt/model_loader/loader.py`
  - `ShardedStateLoader.save_model()` (第 1462 行)
  
- **示例脚本**: `/workspace/examples/runtime/engine/save_sharded_state.py`

---

## 方法二：使用 ModelOpt FP8 量化（NVIDIA Model Optimizer）

如果您使用 NVIDIA ModelOpt 进行 FP8 量化，可以使用此方法。

### 步骤 1: 量化并导出模型

```bash
python examples/usage/modelopt_quantize_and_export.py quantize \
    --model-path /path/to/original/model \
    --export-dir /path/to/save/quantized/model \
    --quantization-method modelopt_fp8
```

该命令会：
1. 加载原始 bfloat16/float16 模型
2. 使用 NVIDIA ModelOpt 进行 FP8 量化（需要校准数据集）
3. 将量化后的模型以 HuggingFace 格式导出

**导出的文件结构：**
```
/path/to/save/quantized/model/
├── config.json              # 包含 quantization_config
├── tokenizer.json
├── tokenizer_config.json
├── model-00001-of-XXXX.safetensors  # FP8 量化权重
└── ...
```

### 步骤 2: 加载量化后的模型

```bash
python -m sglang.launch_server \
    --model-path /path/to/save/quantized/model \
    --quantization modelopt
```

或在 Python 中：

```python
import sglang as sgl

llm = sgl.Engine(
    model_path='/path/to/save/quantized/model',
    quantization='modelopt'  # 自动从配置检测 FP8/FP4
)
```

### 使用本地校准数据集（离线环境）

如果您的执行环境不连接外网，可以传递本地校准集路径：

```bash
python examples/usage/modelopt_quantize_and_export.py quantize \
    --model-path /path/to/original/model \
    --export-dir /path/to/save/quantized/model \
    --quantization-method modelopt_fp8 \
    --calib-dataset-path /path/to/local/calibration/dataset \
    --calib-num-samples 512 \
    --calib-batch-size 36
```

**新增参数说明：**
- `--calib-dataset-path`: 本地校准数据集路径（支持自定义格式）
- `--calib-num-samples`: 校准样本数量（默认 512）
- `--calib-batch-size`: 校准批次大小（默认 36）

### 核心实现代码位置

- **量化与导出**: `/workspace/python/sglang/srt/model_loader/loader.py`
  - `ModelOptModelLoader._setup_modelopt_quantization()` (第 2640 行)
  - `ModelOptModelLoader._export_modelopt_checkpoint()` (第 2761 行)
  
- **示例脚本**: `/workspace/examples/usage/modelopt_quantize_and_export.py`

- **配置管理**: 
  - `/workspace/python/sglang/srt/configs/load_config.py` (第 94-97 行)
  - `/workspace/python/sglang/srt/configs/modelopt_config.py`

---

## 两种方法的对比

| 特性 | ShardedStateLoader (原生 FP8) | ModelOpt FP8 |
|------|------------------------------|--------------|
| **量化方式** | 在线量化（加载时量化） | 离线量化（需要校准） |
| **校准数据** | 不需要 | 需要（如 cnn-dailymail） |
| **保存格式** | 分片 safetensors | HuggingFace 格式 |
| **加载方式** | `--load-format sharded_state` | 自动检测 |
| **适用场景** | 快速部署、无需校准 | 高精度量化、生产环境 |
| **依赖** | 无额外依赖 | 需要 NVIDIA ModelOpt |

---

## 常见问题解答

### Q1: 如何验证模型是否已成功保存为 FP8 格式？

检查保存的 safetensors 文件中的数据类型：

```python
from safetensors.torch import safe_open

with safe_open("/path/to/model/model-rank-0-part-0.safetensors", framework="pt") as f:
    for key in f.keys():
        tensor = f.get_tensor(key)
        print(f"{key}: {tensor.dtype}, shape: {tensor.shape}")
        # FP8 量化权重通常显示为 torch.float8_e4m3fn 或 torch.float8_e5m2
```

### Q2: 保存的模型可以在不同 TP 大小的环境下加载吗？

**不可以**。使用 `ShardedStateLoader` 保存的模型是与特定的 `tensor_parallel_size` 绑定的。
- 如果以 `--tensor-parallel-size 1` 保存，必须以相同的 TP 大小加载
- 如需改变 TP 大小，需要从原始模型重新保存

### Q3: ModelOpt FP8 和原生 FP8 有什么区别？

- **ModelOpt FP8**: 使用 NVIDIA ModelOpt 库进行校准感知量化，精度更高，但需要校准数据和额外依赖
- **原生 FP8**: SGLang 内置的 FP8 量化，加载时自动量化，无需校准，部署更简单

### Q4: 如何在保存时控制文件大小？

使用 `--max-file-size` 参数：

```bash
python examples/runtime/engine/save_sharded_state.py \
    --model-path /path/to/model \
    --quantization fp8 \
    --output /path/to/save \
    --max-file-size 10737418240  # 10GB
```

---

## 完整示例工作流

### 场景：在 H800 上部署 Gemma-4 FP8 模型

```bash
# 1. 下载原始模型
git lfs install
huggingface-cli download google/gemma-4b --local-dir /models/gemma-4b-bf16

# 2. 使用原生 FP8 量化并保存
python examples/runtime/engine/save_sharded_state.py \
    --model-path /models/gemma-4b-bf16 \
    --quantization fp8 \
    --tensor-parallel-size 1 \
    --output /models/gemma-4b-fp8-sharded

# 3. 启动服务
python -m sglang.launch_server \
    --model-path /models/gemma-4b-fp8-sharded \
    --load-format sharded_state \
    --quantization fp8 \
    --host 0.0.0.0 \
    --port 30000
```

---

## 相关代码文件索引

1. **核心加载器**: `/workspace/python/sglang/srt/model_loader/loader.py`
   - `ShardedStateLoader` 类（第 1319 行）
   - `ShardedStateLoader.save_model()` 静态方法（第 1462 行）
   - `ModelOptModelLoader` 类（第 2631 行）

2. **示例脚本**:
   - `/workspace/examples/runtime/engine/save_sharded_state.py`
   - `/workspace/examples/usage/modelopt_quantize_and_export.py`

3. **配置定义**:
   - `/workspace/python/sglang/srt/configs/load_config.py`
   - `/workspace/python/sglang/srt/layers/quantization/fp8.py`

4. **Engine API**:
   - `/workspace/python/sglang/srt/entrypoints/engine.py`
   - `Engine.save_sharded_model()` 方法（第 1089 行）

---

## 总结

✅ **SGLang 完全支持将 FP8 量化权重保存到本地磁盘**

您可以根据需求选择：
- **快速部署** → 使用 `ShardedStateLoader` + `--quantization fp8`
- **高精度量化** → 使用 `ModelOptModelLoader` + `--quantization modelopt_fp8`

两种方法都已过充分测试并在生产环境中使用。
