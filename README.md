# 动手学深度学习 每日 40 分钟

基于 D2L 教材、官方源码和 UC Berkeley STAT 157 的中文自学课程，共 136 节。每节包括阅读、PyTorch 实验、作业、参考答案和课件。

学习时间为每天 20:00（Asia/Taipei，UTC+8），每节约 40 分钟：阅读 10 分钟、代码练习 20 分钟、作业及核对 10 分钟。完整路线约 4.5 个月。

## 纯本地实践

所有核心实验在学习者自己的电脑上完成：本地 Python、Jupyter、PyTorch，CPU 小规模示例为基线，本机 CUDA 或 Apple MPS 为可选加速。第 133–134 节已改为本地环境复现、数据与检查点管理、训练恢复、Jupyter 和硬件预算；多设备训练使用单机模拟。无需 Colab、SageMaker、EC2、云账号或付费算力。每日资料生成与推送继续由 Work 云端任务负责。

## 从这里开始

- [完整课程目录](CURRICULUM.md)
- [可下载或在本地浏览的学习计划](study-plan.html)
- [课程数据](curriculum.json)
- [学习与交付进度](progress.json)
- [每节交付规范](docs/teaching-spec.md)
- [来源与许可说明](docs/source-notices.md)

## 当前状态

ChatGPT Work 云端已交付至第 035/136 节。已推送 35 节，已确认完成 0 节。下一节为 036。执行与打印范围见 [第 035 节验证记录](lessons/035/validation.json)。

- [第 035 节笔记](lessons/035/notes.html)
- [第 035 节六页课件](lessons/035/slides.html)
- [第 034 节笔记](lessons/034/notes.html)
- [第 034 节六页课件](lessons/034/slides.html)
- [第 033 节笔记](lessons/033/notes.html)
- [第 033 节六页课件](lessons/033/slides.html)
- [第 032 节笔记](lessons/032/notes.html)
- [第 032 节六页课件](lessons/032/slides.html)
- [第 031 节笔记](lessons/031/notes.html)
- [第 031 节六页课件](lessons/031/slides.html)
- [第 030 节笔记](lessons/030/notes.html)
- [第 030 节六页课件](lessons/030/slides.html)
- [第 029 节笔记](lessons/029/notes.html)
- [第 029 节六页课件](lessons/029/slides.html)
- [第 028 节笔记](lessons/028/notes.html)
- [第 028 节六页课件](lessons/028/slides.html)
- [第 027 节笔记](lessons/027/notes.html)
- [第 027 节六页课件](lessons/027/slides.html)
- [第 026 节笔记](lessons/026/notes.html)
- [第 026 节六页课件](lessons/026/slides.html)
- [第 025 节笔记](lessons/025/notes.html)
- [第 025 节六页课件](lessons/025/slides.html)
- [第 024 节笔记](lessons/024/notes.html)
- [第 024 节六页课件](lessons/024/slides.html)
- [第 023 节笔记](lessons/023/notes.html)
- [第 023 节六页课件](lessons/023/slides.html)
- [第 022 节笔记](lessons/022/notes.html)
- [第 022 节六页课件](lessons/022/slides.html)
- [第 021 节笔记](lessons/021/notes.html)
- [第 021 节六页课件](lessons/021/slides.html)
- [第 020 节笔记](lessons/020/notes.html)
- [第 020 节六页课件](lessons/020/slides.html)
- [第 019 节笔记](lessons/019/notes.html)
- [第 019 节六页课件](lessons/019/slides.html)
- [第 018 节笔记](lessons/018/notes.html)
- [第 018 节六页课件](lessons/018/slides.html)
- [第 017 节笔记](lessons/017/notes.html)
- [第 017 节六页课件](lessons/017/slides.html)
- [第 016 节笔记](lessons/016/notes.html)
- [第 016 节六页课件](lessons/016/slides.html)
- [第 015 节笔记](lessons/015/notes.html)
- [第 015 节六页课件](lessons/015/slides.html)
- [第 014 节笔记](lessons/014/notes.html)
- [第 014 节六页课件](lessons/014/slides.html)
- [第 013 节笔记](lessons/013/notes.html)
- [第 013 节六页课件](lessons/013/slides.html)
- [第 012 节笔记](lessons/012/notes.html)
- [第 012 节六页课件](lessons/012/slides.html)
- [第 011 节笔记](lessons/011/notes.html)
- [第 011 节六页课件](lessons/011/slides.html)
- [第 010 节笔记](lessons/010/notes.html)
- [第 010 节六页课件](lessons/010/slides.html)
- [第 009 节笔记](lessons/009/notes.html)
- [第 009 节六页课件](lessons/009/slides.html)
- [第 008 节笔记](lessons/008/notes.html)
- [第 008 节六页课件](lessons/008/slides.html)
- [第 007 节笔记](lessons/007/notes.html)
- [第 007 节六页课件](lessons/007/slides.html)
- [第 006 节笔记](lessons/006/notes.html)
- [第 006 节六页课件](lessons/006/slides.html)
- [第 005 节笔记](lessons/005/notes.html)
- [第 005 节六页课件](lessons/005/slides.html)
- [第 004 节笔记](lessons/004/notes.html)
- [第 004 节六页课件](lessons/004/slides.html)
- [第 003 节笔记](lessons/003/notes.html)
- [第 003 节六页课件](lessons/003/slides.html)
- [第 002 节笔记](lessons/002/notes.html)
- [第 002 节六页课件](lessons/002/slides.html)
- [第 001 节笔记](lessons/001/notes.html)
- [第 001 节六页课件](lessons/001/slides.html)

HTML 可下载到同一目录后用本机浏览器打开，课件支持浏览器打印。

## 每节学习包

每次在 `lessons/NNN/` 保存 `notes.html`、`lesson.py`、`lesson.ipynb`、`homework.txt`、`answers.html` 和 `slides.html`。答案与作业分开，课件为 5–7 页可浏览、可打印的 HTML。学习包完成检查后，以一次提交保存全部文件和进度。

已推送与已确认完成分开记录。完成进度由学习者的反馈或作业更新。个人原始反馈及运行凭据不写入公开仓库。

## 三项主要参考

1. [Dive into Deep Learning](https://d2l.ai/)：内容范围与章节编号。
2. [d2l-ai/d2l-en](https://github.com/d2l-ai/d2l-en)：代码、依赖与辅助函数。
3. [UC Berkeley STAT 157 2019 春季课表](https://courses.d2l.ai/berkeley-stat-157/syllabus.html)：教学组织、讲义、视频与作业参考。

[中文教材](https://zh.d2l.ai/)辅助理解。历史课程中的 MXNet 示例如经改编，会注明与 PyTorch 实现的差异。自编参考答案不代表大学课程的官方标准答案。
