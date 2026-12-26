# Desktop Agent export review · 桌面 Agent 导出复核

## 从旧任务继续

1. 保留旧版程序、原始乐谱和完整的运行目录。把新版解压到新目录，使用新版环境和原任务目录的绝对路径。重新启动程序，以便生成新版口令。不要在已有清单上重新切片。
2. 让桌面 Agent 用下方命令检查进度。优先复看 `first_required_retry`，然后处理 `first_pending`。每个窗口对照原图，按原有规范保存。只有待处理窗口和必要重试都清零，才能进行最终复核。
3. 完成所有记号补录后运行 `marks-review`。逐页比对原谱、切片和已存记号，尤其检查文字、保持音、重音、力度、渐强渐弱方向、连线、全休止和技法。发现遗漏先更正并保存，再获取新的页面令牌。确认说明应具体写明位置和所见内容。不得自动批量确认。
4. 继续检查下一页。全部确认后，按原口令完成其余检查，并以原页码范围编译。检查 `ok`、`requires_review`、`mark_audit` 和拍值报告。若出现警告，请保留待核对状态。目录中的旧文件不能证明本次编译成功。

## Upgrade and resume

Keep the previous installation, input and full run directory. Extract the new build to a separate location. Run the commands from the new project root using its interpreter and the absolute path of the existing run. If the run already has a manifest, resume it without repeating preparation. Use the page range originally selected when compiling.

```sh
python -X utf8 -m app.agent_step4_cli status --brief --run-dir "<RUN_DIR>"
python -X utf8 -m app.agent_step4_cli marks-review --run-dir "<RUN_DIR>"
python -X utf8 -m app.agent_step4_cli marks-review --run-dir "<RUN_DIR>" --confirm <PAGE> --token "<TOKEN>" --evidence "<specific visual findings and corrections>"
python -X utf8 -m app.agent_step4_cli compile --run-dir "<RUN_DIR>" --pages "<ORIGINAL_RANGE>"
```

Replace the placeholders. Omit `--pages` for a run covering the entire score. Use the updated Agent instructions to transcribe and save each missing window. Handle `first_required_retry` and `first_pending` before checking marks. Serial execution works when parallel workers are unavailable.

Compare each original page with the returned windows and their saved text, dynamics, articulations, wedges, slurs, techniques and rests. Fix missing marks via `save` and refresh the review token. Confirm only pages actually inspected. A saved correction invalidates the affected page’s previous confirmation. Finish the remaining checks in the generated instructions before compiling.

A blocked compile returns a nonzero exit code. A successful export can still need musical review. Inspect `requires_review`, `mark_audit` and the beat report. Mark counts can flag missing categories but cannot establish note-by-note accuracy. Previous exports are not retroactively repaired.
