# ResearchLens 项目文档

项目开发文档总入口见 [docs/README.md](../README.md)。

存放 ERD、PRD、设计说明、接口文档等项目资料。

## 目录

- `issues/` — 开发过程中的重要问题记录与解决方案，便于之后检索。
- ERD、PRD、设计说明等可直接放在本目录；内部 DOCX/PDF 不提交 Git。

## 文档索引

| 文档 | 位置 | 说明 |
|---|---|---|
| 数据库设计说明书（ERD） | `C:\Users\Administrator\Desktop\work\ResearchLens-企业文档\word\07-研镜ResearchLens-数据库设计说明书ERD-V1.0.docx` | 8 张逻辑表、数据字典、关系、索引、DDL |
| ERD 图 | `C:\Users\Administrator\Desktop\work\ResearchLens-企业文档\assets\erd.png` | 8 表实体关系图 |
| PRD | `C:\Users\Administrator\Desktop\work\ResearchLens-企业文档\03-研镜ResearchLens-产品需求文档PRD-V1.0.pdf` | 产品需求文档 |
| 技术架构与数据设计 | `C:\Users\Administrator\Desktop\work\ResearchLens-企业文档\05-研镜ResearchLens-技术架构与数据设计说明书-V1.0.pdf` | 数据模型与架构 |
| 开发计划 | `C:\Users\Administrator\Desktop\work\ResearchLens-企业文档\ResearchLens-项目开发计划.xlsx` | 82 项任务与里程碑 |
| 数据加载日志与重试 | [`../data-load-log.md`](../data-load-log.md) | `logs.data_load_log`、当前人工重跑方案、未来扩展点 |

## 约定

- 可提交的文档优先用 Markdown；内部 DOCX/PDF 体积大且含内部信息，不提交 Git。
- 企业文档统一放在 `C:\Users\Administrator\Desktop\work\ResearchLens-企业文档`。
- 重要问题记录到 `issues/`，命名 `NNN-简短标题.md`，并更新 `issues/README.md` 索引。
