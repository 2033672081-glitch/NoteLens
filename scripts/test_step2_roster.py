r"""CLI runner & multi-model benchmark tool for Step 2 Global Score Roster.

Examples:
  # 1) Local geometry dry-run (0 API calls; inspect #1..#N numbered pages & left strips)
  python -X utf8 scripts/test_step2_roster.py \
      --pdf "path/to/La_Mer.pdf" --pages 1-10 --local-only

  # 2) Full Step 2 run using configured model in outputs/llm_config.json
  python -X utf8 scripts/test_step2_roster.py \
      --pdf "path/to/La_Mer.pdf" --pages 1-10

  # 3) Override vision model for side-by-side comparison
  python -X utf8 scripts/test_step2_roster.py \
      --pdf "path/to/La_Mer.pdf" --pages 1-10 --vision-model gemini-2.5-pro --tag gemini25pro
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.paths import get_roster_out_root  # noqa: E402
from app.score_roster import run_step2_roster  # noqa: E402

DEFAULT_OUT_ROOT = get_roster_out_root()


def _safe_name(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", s).strip("_") or "run"


def main() -> int:
    parser = argparse.ArgumentParser(description="第 2 步：全曲乐器总表、分声部、移调与元信息自动化测试脚本")
    parser.add_argument("--pdf", required=True, help="输入乐谱 PDF 路径")
    parser.add_argument("--pages", default="1-10", help="页码范围，如 1-10 或 1,3,5-8（留空=全本）")
    parser.add_argument("--out-dir", default="", help="输出目录（默认保存到 outputs/step2_roster，可通过 NOTELENS_ROSTER_OUT_ROOT 覆盖）")
    parser.add_argument("--tag", default="", help="实验标签（如 qwen_vl_max / gemini_pro），用于区分不同模型输出目录")
    parser.add_argument("--local-only", action="store_true", help="仅跑本地几何检行与画编号图，不调外部 API")
    parser.add_argument("--mode", choices=["sequential", "parallel"], default="sequential", help="sequential 顺序透传上页状态（推荐高精）；parallel 并发")
    parser.add_argument("--workers", type=int, default=4, help="parallel 模式并发数")
    parser.add_argument("--no-left-strip", action="store_true", help="消融开关：不附加左缘高清裁条，只发整页图")
    parser.add_argument("--dpi", type=int, default=200, help="PDF 拆图 DPI（默认 200）")
    parser.add_argument("--vision-model", default="", help="临时覆盖视觉模型名（不改动 llm_config.json）")
    parser.add_argument("--temperature", default="", help="临时覆盖 temperature（留空沿用配置）")
    parser.add_argument("--max-tokens", type=int, default=0, help="临时覆盖 max_tokens（0 沿用配置）")
    parser.add_argument("--no-json-mode", action="store_true", help="关闭 response_format=json_object（适配部分不支持的网关）")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"[ERROR] 找不到 PDF 文件: {pdf_path}", file=sys.stderr)
        return 1

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = _safe_name(args.tag or ("local_only" if args.local_only else (args.vision_model or "default")))
        out_dir = DEFAULT_OUT_ROOT / f"{_safe_name(pdf_path.stem)}_p{_safe_name(args.pages)}_{tag}_{stamp}"

    print(f"[Step 2] PDF: {pdf_path}")
    print(f"[Step 2] Pages: {args.pages} | Mode: {'local-only' if args.local_only else args.mode} | Out: {out_dir}")

    roster = run_step2_roster(
        pdf_path=pdf_path,
        out_dir=out_dir,
        pages_spec=args.pages,
        local_only=args.local_only,
        mode=args.mode,
        workers=args.workers,
        include_left_strip=not args.no_left_strip,
        dpi=args.dpi,
        vision_model_override=args.vision_model or None,
        temperature_override=args.temperature if args.temperature != "" else None,
        max_tokens_override=args.max_tokens if args.max_tokens > 0 else None,
        json_mode=not args.no_json_mode,
    )

    m = roster["metrics"]
    tracks = roster.get("tracks") or []
    print("\n=== 运行完成 ===")
    print(f"耗时: {m['elapsed_sec']}s (本地几何: {m['local_geom_sec']}s) | API 调用: {m['api_calls']} 次 | Token: {m['usage']['total_tokens']}")
    print(f"细化轨道数: {len(tracks)} | 最大总行数: {sum(int(t.get('max_staves', 1)) for t in tracks)}")
    if m.get("pages_needs_human_check"):
        print(f"[警告] 以下页码需人工复核: {m['pages_needs_human_check']}")
    print(f"JSON:   {out_dir / 'step2_roster.json'}")
    print(f"Report: {out_dir / 'step2_roster_report.md'}")
    print(f"Metric: {out_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
