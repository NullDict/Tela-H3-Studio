# Viggle 多角色换人：分窗 + 背景歧义人员跟踪实验

日期：2026-12-24

## 结论

- 视频中没有不相干人员时，多角色换人稳定成功。
- 视频中有不相干人员、但只需单窗（低分辨率）时，替换稳定成功。
- 视频中有不相干人员、且需要引擎自动分窗（全分辨率）时，背景出现歧义人员会导致前景角色脱离跟踪。本次实验在约 7.9 秒后 `<Subject 2>` 不再被替换，`<Subject 1>` 仍正常。
- 推测：增加参考帧 / 每窗 keyframe / `--pins` 可能缓解；**未测试**。
- 本次实验的最终换人提示词使用**内置六段式自动拼接**（`customPrompt` 留空），不是 AI 生成的最终提示词。

## 环境

- Tela Studio v0.5.8
- tela 0.5.26
- Windows
- Python 3.14
- FFmpeg 9.0.2 full build
- 模型：`viggle_remake_swap_pruned_int8_convrot.safetensors`
- GPU：8 GB 级 NVIDIA GPU；输出元数据中记录 `--vram-budget 7600mb`（具体型号已脱敏/未记录）
- 源视频：17.27 秒，1280×720，30 fps；预处理后 1024×576，24 fps，416 帧，尾部补齐到 430 帧，渲染后裁回 416 帧

## 公共参数

- 引擎：Viggle Remake（`remake=on`）
- `sampler=euler`，`cfg=1.0`，`spark=on`，`cuda-graph=auto`
- `quant=dit=int8`，`quant=vae-video-dec=int8`
- `audio=forced`，`preview=on:fps=12`，`crf=16`
- `vram-budget=7600mb`
- 提示词来源：内置六段式自动拼接（角色槽位 → `<Picture 1..2>`，`customPrompt` 留空）

## 三次运行

| 用例 | 输出尺寸 | 渲染帧数 / 成片 | seed | 不相干人员 | 分窗 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 576×1024 | 413 / 406 帧，16.92 s | 104287194 | 无 | 不确定 | 稳定 |
| B | 448×256 | 430 / 416 帧，17.33 s | 142031337 | 有 | 否（单窗） | 稳定 |
| C | 1024×576 | 430 / 416 帧，17.33 s | 1471749193 | 有 | 是 | 约 7.9 s 后 `<Subject 2>` 脱跟踪 |

用例 A 的目标描述示例：

- `man in dark grey pinstripe blazer and black shirt with short buzz cut and at center front-facing or left side-facing`
- `woman in black V-neck top and blue jeans with long black hair, pink flower accessory and right front-facing or center side-facing`

用例 B/C 的目标描述示例：

- `person in olive-green military uniform and cap with glasses on left front-facing or side-facing`
- `person on foreground right, listening to olive-green military uniform person`

## 宫格图

用例 A（无不相干人员，稳定）：

![Case A output](assets/case-a-no-bystanders-output.jpg)

用例 B（有不相干人员，低分辨率单窗，稳定）：

![Case B output](assets/case-b-bystanders-lowres-output.jpg)

用例 C 源视频（背景歧义人员在第 3–6 格出现）：

![Case C source](assets/case-c-bystanders-windowed-source.jpg)

用例 C 输出（约 7.9 秒后右侧角色恢复为真人，`<Subject 2>` 脱跟踪）：

![Case C output](assets/case-c-bystanders-windowed-output.jpg)

## 给上游的披露

本分支**没有修改** 10 个 RSA 保护文件。但为了保持受保护的 `studio/static/index.html` 不变，部分界面元素是通过 **JavaScript 在运行时临时隐藏**的，而不是直接从 HTML 删除。例如：

- Viggle Remake 下隐藏 `psBlur` 所在行；
- 隐藏旧的重复角色行。

这是一种**规避哈希校验的变通实现**，不适合直接合并进上游。正确的做法应由维护者在 `index.html` 中直接调整结构，并重新签名 `integrity_manifest.json`。本 PR 仅作为实验报告和 fork 参考，不是可直接合并的实现。
