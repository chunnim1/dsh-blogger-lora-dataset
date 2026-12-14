---
name: blogger-lora-dataset
description: 读取博主主页（微博、小红书、X/Twitter、Facebook 等）的全部推文文字（不下载图片、视频、音频），生成不少于 100 轮对话的 LoRA 微调数据集（OpenAI messages JSONL），并校验轮数与格式。
whenToUse: 用户要求把某个博主/UP主/主播的主页或推文做成 LoRA 微调训练数据集、对话数据集、SFT 数据，或明确要求"只读文字、不下载"时使用。
user-invocable: true
---

# 博主 LoRA 对话数据集

把一个博主的**文字内容**转成 LoRA 微调用的对话数据集。**不下载任何图片/视频/音频，不做语音识别**；只用推文文字（与引用正文）。输出为 OpenAI `messages` 格式的 JSONL，每行一条对话，**1 轮 = 1 条 assistant 回复**，数据集至少 100 轮。

## 路径与工具

- 脚本（纯标准库，无需 pip）：`<技能基目录>\scripts\lora_dataset.py`（`<技能基目录>` = skill 注入内容里 `<skill_resources>` 的 Base directory）
- Python：`C:\Program Files\Python315\python.exe`
- X 抓取脚本（复用 blogger-persona，只取文字）：`<blogger-persona 技能基目录>\scripts\x_scrape.py`（本机亦在 `C:\Users\Admin\.dsh\skills\blogger-persona\scripts\x_scrape.py`）
- 可选风格参考（已生成的博主角色卡）：`D:\我的角色卡\<平台>-<名>-角色卡.json`，用 `--persona` 传入
- 工作目录：`<当前工作区>\persona-analysis\lora-<平台>-<handle>`（下文用 `<work>` 指代）

## 流程

### A. 获取推文文字

- **X/Twitter**：
  `"C:\Program Files\Python315\python.exe" "C:\Users\Admin\.dsh\skills\blogger-persona\scripts\x_scrape.py" <handle> --out "<work>\scrape" --limit 1000`
  输出 `scrape\tweets.json`（字段：id/text/time_text/pinned/link/reply/repost/like/view/is_retweet/has_video/has_photo）。若用户已提供 `tweets.json` / 推文 TXT，可直接用。
- **微博 / 小红书 / Facebook 等**：用 ego 浏览器（持久化登录）打开博主主页，滚动、展开全文，把每条博文的正文、时间、链接采集为同样结构的 `tweets.json`（或 jsonl，每行 `{id,text,time,link,...}`）。只取文字，不碰图片/视频。
- 抓取失败如实说明（登录/风控/结构变化），**不要编造推文**。

### B. 准备语料

```
"C:\Program Files\Python315\python.exe" "<skill>\scripts\lora_dataset.py" prepare --input "<work>\scrape\tweets.json" --out "<work>\dataset"
```

会自动去掉空文本、去重、排除转推（可加 `--include-retweets` 保留），写出 `posts.jsonl`、`posts.md`、`meta.json`。

### C. 写训练对话（关键步骤，由 AI 亲自撰写）

先通读 `posts.md`，总结博主的话题类型、口头禅、观点与说话方式，然后**亲手写** `<work>\dataset\pairs.json`，格式：

```json
[
  {"source_id": "推文id", "user": "粉丝的一个问题", "assistant": "博主口吻的回答"},
  {"source_id": "推文id", "user": "...", "assistant": "..."}
]
```

要求：
- 问得像真实粉丝/路人（短、口语化、有情绪或质疑），不要一问一答都像教科书。
- 答必须是该博主在这些推文里真实持有的观点、经历、口头禅与说话习惯的**改写**，不编造新事实、不编造推文里没出现的人物/数据；不整段照抄原推。
- 覆盖不同话题、不同提问角度（求解释 / 求推荐 / 反驳 / 追问 / 闲聊 / 催更 / 踩雷吐槽等），中英文跟随博主语言。
- **至少写到 100 轮**（100 个问答对）；素材不足时由 AI 继续写，脚本的自动填充只是兜底。
- 不写图片描述、OCR、语音/视频转写内容。

### D. 生成数据集

```
"C:\Program Files\Python315\python.exe" "<skill>\scripts\lora_dataset.py" build ^
  --posts "<work>\dataset\posts.jsonl" --out "<work>\dataset" ^
  --pairs "<work>\dataset\pairs.json" --min-rounds 100
```

可选：`--persona "<work>\...\角色卡.json"` 写入 system prompt；`--system "..."` 直接给 system；`--val-ratio 0.1`。
轮数不足 100 时脚本按帖子模板自动补齐并继续；若连自动也补不齐会以退出码 3 报"素材不足"，此时继续由 AI 手写 pairs 再重跑。输出：`dataset.jsonl`（全量）、`train.jsonl`、`val.jsonl`、`system_prompt.txt`、`groups.json`、`report.json`、`report.md`；同一来源的变体被分进同一组，按组划分 train/val，避免泄漏。

### E. 校验（必须）

```
"C:\Program Files\Python315\python.exe" "<skill>\scripts\lora_dataset.py" validate --dataset "<work>\dataset\dataset.jsonl" --min-rounds 100
```

必须 `ok: true` 才能交付。校验 role 合法、system 只在开头、user/assistant 交替、内容非空、轮数 ≥100。

### F. 交付

给出 `dataset.jsonl` 路径、轮数/示例数、train/val 轮数、去重数、成功率；提醒用户数据为博主公开推文改写、仅供个人微调使用。

## 数据与安全约束

- 只读文字：**不下载媒体、不转写、不做音视频识别**。
- 不将敏感个人隐私（手机号/住址/身份证等）放入训练集；写不清或来源不确定的不写。
- 不生成可辨识未成年人或真实他人的虚假事实。
- 交付前必须以 `validate` 的 `ok: true` 为准，不能口述"通过"。

## 失败处理

- 抓取 0 条：换 `--headed` 重试一次；仍 0 条就改 ego 浏览器；不要伪造。
- 轮数不足：AI 继续手写 pairs（正常路径）；脚本自动填充会用模板重复问答。
- 命令报错：读 stderr，修依赖/变量后重试一次；仍失败如实汇报。
