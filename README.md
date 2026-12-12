# SnapRef for Forge Neo

Anima 的单图角色参考，作为 Forge Neo 的内置面板。给 Anima 一张角色图，提示词只写场景（姿势、地点、光线），发色、瞳色、服装来自参考图并跟随新姿势。移植自 ComfyUI 节点 [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef)（Apache-2.0），机制完全一致：参考流只算一次（sigma 0 + ref LoRA + 专用 RoPE 位置），每层自注意力的 K/V 被缓存，之后每步前插进目标分支（tgt LoRA 常开）。默认只有正向分支读参考；多张参考按 log-sum-exp 精确合并权重。

不改动 `backend/`、`modules/`、`modules_forge/`：删除本目录即卸载。

## 安装

1. 本目录放在 `extensions/sd-webui-forge-snapref/`（已就位则跳过）。
2. 下载适配器权重放进 `models/Lora/`：
   - **`snapref_v2a.safetensors`**（稳定版，推荐）——[Civitai](https://civitai.com/models/3028191/snapref?modelVersionId=3457619) 或 [HuggingFace](https://huggingface.co/0ppxnhximxr/snapref-v2a)；
   - `snapref_v2s_pre1.safetensors`（v2s 预览，cs/char 与 v2a 逐位一致）也可用；FP8 变体同样支持（自动反量化为 bf16）。
   - 也可以放任何 `anima_ref_kv/1` 格式的文件；名字含 `snapref` 的会直接出现在下拉里，其它名字靠文件头识别。
3. 重启 WebUI。

## 使用

txt2img / img2img 的脚本区里展开 **SnapRef 角色参考**：

1. 打开开关，下拉里选适配器。
2. 放入参考图（第 2、3 张可选，须是**同一个角色**，例如半身照管脸 + 全身照管服装）。
3. 提示词只写场景，例如：
   ```
   masterpiece, best quality, score_7, safe, 1girl, solo, full body, sitting, crossed legs, bench, street, night
   ```
   不要写角色名、外貌标签或画师——这些由参考图提供。

| 选项 | 说明 |
|---|---|
| 模式 `cs` | 角色 + 画风都来自参考图 |
| 模式 `char` | 只要角色；画风由底模和提示词决定（把画师写进正向提示词） |
| 强度 | 线性：1 = 训练权重，0 = 关闭，2 = 两倍（每张图独立权重见下） |
| 保真度 | 1 = 保留参考图全部细节；调低则更听从提示词（约慢 12%；「负面分支也读参考」或「参考引导」打开时无效） |
| 参考图 2/3 权重 | 0 = 跳过这张（不耗编码时间） |
| 多图布局 | `separate` = 每张单独编码（更清晰）；`stitch` = 拼成一张（与单图同速，权重固定 1） |
| 参考分辨率 | 参考图大于该面积（MP）时等比缩小；训练时不超过 1.0 |
| 参考描述 | 可选：参考图的外观标签（性别、solo、发色、服装），不要写角色名或画师 |
| 负面分支也读参考 | 默认关（训练默认）；打开后更弱、更听从提示词 |
| 高级：参考引导 | 每步多一次「无参考」前向（约 2 倍注意力开销）；作用终点约 0.6 更快；颜色修正 APG/rescale |

所有设置写进生成信息（`SnapRef *` 字段），支持从图片反填。

## 限制与排障

- **适配器不是普通 LoRA**：不要写成 `<lora:snapref_v2a:1>`，只能在本面板使用；它出现在 LoRA 列表里是正常的。
- **不能与 Anima 自带的参考功能同时用**：`[Anima] Enable Reference`（配 img2img 底图）或 Image Stitch 激活时，本扩展会自动跳过并在控制台说明原因。
- **不支持视频**（多帧 latent）；不支持 `style` 模式与 Mix 节点（需要 v2s 的 style 分支）；不支持 52 块（3.8B）模型。
- **底模**：适配器按 Anima base v1.0（28 块）训练。28→40 块（Anima-2.9B）的层路由已实现，机制可用、质量未验证。fp16 底模会数值溢出（上游已知），请用 bf16 加载。
- **出全黑图（NaN）**：注意力后端（SageAttention 的 fp16 管线）在这套数值下溢出。把注意力后端换成 PyTorch（设置里选，或启动加 `--disable-sage`），或降低强度/换 fp8 适配器。控制台会有对应的 SnapRef 警告。
- **编译预设**：开启 sd_forge_compile 时钩子可能被绕过；若出图完全不理会参考图，把 Compile 面板选为 Disable（届时控制台有警告）。
- **Spectrum**：`参考引导` 关闭时正常；打开则与 Spectrum 的步预测冲突（有警告）。
- **API**：本扩展的参考图只能在网页界面里传（Forge 的 API 不支持给脚本参数传图），其余参数都能通过 API 的 `alwayson_scripts` 传。
- **显存**：参考 K/V 约 0.9 GB / MP（28 块，bf16；40 块约 1.3 GB），另加适配器权重的设备副本；采样结束即自动挪回内存，高分修第二遍复用缓存。

## 测试

```bat
G:\sd-webui-forge-neo-aki-v1\python\python.exe -I extensions\sd-webui-forge-snapref\run_tests.py
```

38 个测试：适配器文件格式、块路由（28→40 与 Forge 的 BLOCK_MAPPINGS 对齐）、LoRA hook == 合并权重（两种 manual-cast 模式）、参考 K/V 录制 == 合并权重模型的手工前插、加权/行掩码注意力 == float64 精确 softmax（CPU + CUDA bf16/fp16/f32）、整链路经 Forge 真实 `sampling_function` 与逐位 oracle 一致、缓存/释放、脚本挂载与界面构建。

## 许可

代码 Apache-2.0（移植自 ArcAnima/SnapRef）。适配器权重另有其自己的许可（CircleStone 衍生，非商用，见 SnapRef 的模型页）；用 Anima 生成的图片同样受其约束。
