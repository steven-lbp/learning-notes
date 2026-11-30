# 图片来源与保存约定

本目录存放 OPD 笔记引用的图片，正文使用相对路径。流程图优先保留 SVG；截图和生成位图保存为 PNG、WebP、JPEG 等实际文件。文件名写清内容，移动主题时一起移动 Markdown 和图片目录。

This directory stores images used by the OPD notes, referenced through relative paths. Prefer SVG for diagrams and actual PNG, WebP, or JPEG files for screenshots and generated bitmaps. Use descriptive filenames, and move images together with their Markdown notes.

```markdown
![OPD 流程](images/opd-training-loop.svg)
```

## 来源

| 文件 | 来源 |
| --- | --- |
| `sft-vs-opd-token-supervision.svg` | 学习对话中的质数判断示意图，对照 SFT 与 OPD 的第二和第三个 token 位置 |
| `opd-training-loop.svg` | 原学习对话中的 SVG，补充白底、字体与标题 |
| `opsd-training-loop.svg` | 原学习对话中的 SVG，补充白底、字体与标题 |
| `teacher-organization.svg` | 根据原对话文字和箭头示意补画的关系图 |
| `mimo-deepseek-token-distributions.svg` | 根据 A/B/C 概率示例补画，比较 sampled-token 与 full-vocabulary 信号 |
| `source-model-comparison.png` | 原对话中上传的文章长截图 |

| File | Origin |
| --- | --- |
| `sft-vs-opd-token-supervision.svg` | Prime-number example from the learning conversation, comparing SFT and OPD at the second and third token positions |
| `opd-training-loop.svg` | SVG from the learning conversation, with a white background, fonts, and title added |
| `opsd-training-loop.svg` | SVG from the learning conversation, with a white background, fonts, and title added |
| `teacher-organization.svg` | Relationship diagram redrawn from the conversation's text and arrows |
| `mimo-deepseek-token-distributions.svg` | Redrawn from the A/B/C probability example to compare sampled-token and full-vocabulary signals |
| `source-model-comparison.png` | Original long article screenshot uploaded in the conversation |
