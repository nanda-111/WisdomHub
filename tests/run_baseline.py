"""
WisdomHub — 重构基线验证脚本

功能:
  1. 调用当前项目的完整推理流程
  2. 使用固定测试数据
  3. 保存输出结果
  4. 输出运行耗时

要求:
  - 不修改原有 scripts/ 代码
  - 通过 subprocess 调用原有脚本
  - 执行完整流程: extract → retrieve → predict → eval

使用方法:
  python tests/run_baseline.py --dataset mmlb --run-name baseline_test --truncate 2
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ============================================================
# 配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = PROJECT_ROOT / "tests" / "baseline"
INPUT_DIR = BASELINE_DIR / "input"
OUTPUT_DIR = BASELINE_DIR / "output"

SCRIPTS_DIR = PROJECT_ROOT / "scripts"


class BaselineRunner:
    """封装基线运行逻辑"""

    def __init__(self, dataset: str, run_name: str, truncate_len: int | None = None):
        self.dataset = dataset
        self.run_name = run_name
        self.truncate_len = truncate_len
        self.start_time = datetime.now()
        self.results: dict[str, dict] = {}

    # ---------- 工具方法 ----------

    def _run_cmd(self, cmd: list[str], step_name: str, cwd: str | None = None) -> subprocess.CompletedProcess:
        """运行命令并记录耗时"""
        print(f"\n{'=' * 60}")
        print(f"▶ [{step_name}] 开始执行")
        print(f"  命令: {' '.join(cmd)}")
        print(f"{'=' * 60}")

        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=cwd or str(PROJECT_ROOT), capture_output=False)
        elapsed = time.perf_counter() - t0

        if result.returncode != 0:
            print(f"  [FAIL] [{step_name}] 失败! 返回码: {result.returncode}")
            self.results[step_name] = {"status": "FAILED", "elapsed": elapsed, "returncode": result.returncode}
        else:
            print(f"  [OK] [{step_name}] 完成! 耗时: {elapsed:.2f}s")
            self.results[step_name] = {"status": "OK", "elapsed": elapsed, "returncode": 0}

        return result

    def _find_latest_json(self, directory: Path) -> Path | None:
        """找到目录下最新的 JSON 文件（排除 _results.json）"""
        json_files = [f for f in directory.glob("*.json") if not f.name.endswith("_results.json")]
        if not json_files:
            return None
        return max(json_files, key=lambda f: f.stat().st_mtime)

    # ---------- 各步骤 ----------

    def step_extract(self) -> bool:
        """Step 1: 提取文档内容"""
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "extract.py"),
            f"--config-name={self.dataset}",
        ]
        result = self._run_cmd(cmd, "extract")

        # 保存输出快照
        tmp_dir = PROJECT_ROOT / "tmp" / self.dataset
        if tmp_dir.exists():
            dest = OUTPUT_DIR / "extract"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(str(tmp_dir), str(dest), dirs_exist_ok=True)
            print(f"  → 输出快照已保存到: {dest}")

        return result.returncode == 0

    def step_retrieve(self) -> bool:
        """Step 2: 检索"""
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "retrieve.py"),
            f"--config-name={self.dataset}",
        ]
        result = self._run_cmd(cmd, "retrieve")

        # 保存输出快照
        src = PROJECT_ROOT / "data" / self.dataset / "sample-with-retrieval-results.json"
        if src.exists():
            dest = OUTPUT_DIR / "retrieve"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src), str(dest / "sample-with-retrieval-results.json"))
            print(f"  → 输出快照已保存到: {dest}")

        return result.returncode == 0

    def step_predict(self) -> bool:
        """Step 3: 多Agent推理"""
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "predict.py"),
            f"--config-name={self.dataset}",
            f"run-name={self.run_name}",
        ]
        if self.truncate_len is not None:
            cmd.append(f"mdoc_agent.truncate_len={self.truncate_len}")

        result = self._run_cmd(cmd, "predict")

        # 保存输出快照
        result_dir = PROJECT_ROOT / "results" / self.dataset / self.run_name
        if result_dir.exists():
            dest = OUTPUT_DIR / "predict" / self.run_name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(str(result_dir), str(dest), dirs_exist_ok=True)
            print(f"  → 输出快照已保存到: {dest}")

        return result.returncode == 0

    def step_eval(self) -> bool:
        """Step 4: 评估"""
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "eval.py"),
            f"--config-name={self.dataset}",
            f"run-name={self.run_name}",
        ]
        result = self._run_cmd(cmd, "eval")

        # 保存输出快照
        result_dir = PROJECT_ROOT / "results" / self.dataset / self.run_name
        if result_dir.exists():
            results_txt = result_dir / "results.txt"
            if results_txt.exists():
                dest = OUTPUT_DIR / "eval"
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(results_txt), str(dest / f"results_{self.run_name}.txt"))
                print(f"  → 输出快照已保存到: {dest}")

        return result.returncode == 0

    # ---------- 主流程 ----------

    def run_all(self) -> None:
        """运行完整基线流程"""
        print("╔══════════════════════════════════════════════════════════╗")
        print("║       WisdomHub — 重构基线验证                          ║")
        print("╚══════════════════════════════════════════════════════════╝")
        print(f"  数据集:   {self.dataset}")
        print(f"  运行名:   {self.run_name}")
        print(f"  截断长度: {self.truncate_len or '无'}")
        print(f"  开始时间: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  项目根目录: {PROJECT_ROOT}")

        # 确认环境
        print(f"\n  Python: {sys.executable}")
        print(f"  Version: {sys.version}")

        # 执行流程
        steps = [
            ("extract", self.step_extract),
            ("retrieve", self.step_retrieve),
            ("predict", self.step_predict),
            ("eval", self.step_eval),
        ]

        total_start = time.perf_counter()
        for name, func in steps:
            try:
                ok = func()
                if not ok and name in ("extract", "retrieve"):
                    # 前两步失败则中断（后续步骤依赖）
                    print(f"\n  [FAIL] [{name}] 失败，基线运行中断。")
                    break
            except Exception as e:
                print(f"\n  [FAIL] [{name}] 异常: {e}")
                self.results[name] = {"status": "ERROR", "elapsed": 0, "error": str(e)}

        total_elapsed = time.perf_counter() - total_start

        # 输出汇总
        self._print_summary(total_elapsed)
        self._save_report(total_elapsed)

    def _print_summary(self, total_elapsed: float) -> None:
        """打印汇总表"""
        print("\n\n╔══════════════════════════════════════════════════════════╗")
        print("║       基线运行汇总                                       ║")
        print("╚══════════════════════════════════════════════════════════╝")
        print(f"\n  {'步骤':<12} {'状态':<10} {'耗时':<12}")
        print(f"  {'─' * 12} {'─' * 10} {'─' * 12}")

        total_step_time = 0.0
        for name, info in self.results.items():
            status = info.get("status", "UNKNOWN")
            elapsed = info.get("elapsed", 0)
            total_step_time += elapsed
            status_icon = {"OK": "[OK]", "FAILED": "[FAIL]", "ERROR": "[WARN]"}.get(status, "?")
            print(f"  {name:<12} {status_icon} {status:<9} {elapsed:>8.2f}s")

        print(f"  {'─' * 12} {'─' * 10} {'─' * 12}")
        print(f"  {'步骤合计':<12} {'':<10} {total_step_time:>8.2f}s")
        print(f"  {'总耗时':<12} {'':<10} {total_elapsed:>8.2f}s")

    def _save_report(self, total_elapsed: float) -> None:
        """保存运行报告"""
        report = {
            "baseline_version": "dd44340",
            "timestamp": self.start_time.isoformat(),
            "dataset": self.dataset,
            "run_name": self.run_name,
            "truncate_len": self.truncate_len,
            "total_elapsed_seconds": total_elapsed,
            "python_version": sys.version,
            "steps": self.results,
        }
        report_path = OUTPUT_DIR / f"baseline_report_{self.start_time.strftime('%Y%m%d_%H%M%S')}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n  → 报告已保存到: {report_path}")


# ============================================================
# 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="WisdomHub 重构基线验证",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="mmlb",
        help="数据集名称 (default: mmlb)",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="baseline_test",
        help="运行标识名 (default: baseline_test)",
    )
    parser.add_argument(
        "--truncate",
        type=int,
        default=2,
        help="截断样本数用于快速验证 (default: 2)",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="跳过 PDF 提取步骤 (如果已提取过)",
    )
    parser.add_argument(
        "--skip-retrieve",
        action="store_true",
        help="跳过检索步骤 (如果已检索过)",
    )

    args = parser.parse_args()

    runner = BaselineRunner(
        dataset=args.dataset,
        run_name=args.run_name,
        truncate_len=args.truncate,
    )
    runner.run_all()


if __name__ == "__main__":
    main()
