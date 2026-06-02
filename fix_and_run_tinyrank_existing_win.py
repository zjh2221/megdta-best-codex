import os
import re
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(r"E:\megdta")
PYTHON = r"D:\anaconda\envs\megdta3060\python.exe"

TASKS = [
    {
        "name": "FG-TinyRank-0.01",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-TinyRank001",
        "rank_lambda": "0.01",
        "log_name": "davis_fg_tinyrank001_fold0_ep400.log",
    },
    {
        "name": "FG-TinyRank-0.02",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-TinyRank002",
        "rank_lambda": "0.02",
        "log_name": "davis_fg_tinyrank002_fold0_ep400.log",
    },
]

FOLD = 0
EPOCHS = 400
SUMMARY = ROOT / "ci092_tinyrank_summary_fixed.tsv"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def patch_train_py(exp_dir: Path):
    p = exp_dir / "utils" / "train.py"
    txt = p.read_text(encoding="utf-8")

    # 修复之前错误生成的 train_# SGCF...
    txt = txt.replace("train_# SGCF_CI092_TINY_RANK_HOOK", "# SGCF_CI092_TINY_RANK_HOOK")

    # 把残留的 train_loss 统一替换成 loss，避免 backward/item 仍引用旧变量
    txt = re.sub(r"\btrain_loss\b", "loss", txt)

    if "import os" not in txt:
        txt = "import os\n" + txt
    if "import torch" not in txt:
        txt = "import torch\n" + txt
    if "import torch.nn.functional as F" not in txt:
        txt = "import torch.nn.functional as F\n" + txt

    helper = r'''
# ===== SGCF_CI092_TINY_RANK_LOSS =====
def sgcf_tiny_pairwise_ranking_loss(pred, target):
    pred = pred.view(-1)
    target = target.view(-1)

    if pred.numel() <= 1:
        return pred.sum() * 0.0

    target_diff = target.unsqueeze(1) - target.unsqueeze(0)
    mask = target_diff > 0

    if mask.sum() == 0:
        return pred.sum() * 0.0

    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
    return F.softplus(-pred_diff[mask]).mean()
# ===== END SGCF_CI092_TINY_RANK_LOSS =====

'''

    if "def sgcf_tiny_pairwise_ranking_loss" not in txt:
        idx = txt.find("def train(")
        if idx == -1:
            raise RuntimeError(f"Cannot find def train in {p}")
        txt = txt[:idx] + helper + txt[idx:]

    # 如果 hook 不存在，重新插入；如果存在，只修正 train_ 错误即可
    if "SGCF_CI092_TINY_RANK_HOOK" not in txt:
        pattern = re.compile(r"^(\s*)loss\s*=\s*criterion\(y_train_pred,\s*y_train\)", re.M)

        def repl(m):
            indent = m.group(1)
            return (
                f"{indent}# SGCF_CI092_TINY_RANK_HOOK\n"
                f"{indent}mse_loss = criterion(y_train_pred, y_train)\n"
                f"{indent}rank_loss = sgcf_tiny_pairwise_ranking_loss(y_train_pred, y_train)\n"
                f"{indent}rank_weight = float(os.environ.get(\"RANK_LAMBDA\", \"0.01\"))\n"
                f"{indent}loss = mse_loss + rank_weight * rank_loss"
            )

        txt, n = pattern.subn(repl, txt, count=1)
        if n == 0:
            raise RuntimeError(f"Cannot find loss = criterion(...) in {p}")

    p.write_text(txt, encoding="utf-8")

    subprocess.check_call([PYTHON, "-m", "py_compile", str(p)])
    subprocess.check_call([PYTHON, "-m", "py_compile", str(exp_dir / "test.py")])

    print(f"[OK] fixed train.py: {exp_dir.name}")


def parse_record(line, cur_epoch):
    m = re.search(
        r"Test\s+\|\s+\{'mse':\s*([0-9.]+),\s*'rm2':\s*([0-9.]+),\s*'ci':\s*([0-9.]+)\}",
        line,
    )
    if m and cur_epoch is not None:
        return cur_epoch, float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None


def best_records(records):
    if not records:
        e = (None, None, None, None)
        return e, e, e
    return max(records, key=lambda x: x[3]), min(records, key=lambda x: x[1]), records[-1]


def decision(best_ci, best_mse, final):
    if best_ci[3] is None:
        return "invalid"
    if best_ci[3] >= 0.920 and best_ci[1] <= 0.195:
        return "hit_092_run_fold1"
    if best_ci[3] >= 0.919 and best_ci[1] <= 0.195:
        return "near_092_run_fold1"
    if best_ci[3] >= 0.918 and best_ci[1] <= 0.193:
        return "record_candidate"
    return "drop"


def run_one(task):
    exp_dir = task["dir"]
    log_path = exp_dir / "logs" / task["log_name"]
    log_path.parent.mkdir(exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["TARGET_FOLD"] = str(FOLD)
    env["RUN_EPOCHS"] = str(EPOCHS)
    env["DRUG_SUBSTRUCT_MODE"] = "fg"
    env["DRUG_SUBSTRUCT_ALPHA"] = "0.50"
    env["DRUG_VIRTUAL_NODE"] = "0"
    env["RANK_LAMBDA"] = task["rank_lambda"]

    print(f"\n========== Start {task['name']} | fold={FOLD} | epochs={EPOCHS} ==========")
    print(f"[{now()}] cwd = {exp_dir}")
    print(f"[{now()}] log = {log_path}")
    print(f"[{now()}] RANK_LAMBDA = {task['rank_lambda']}")

    records = []
    cur_epoch = None
    status = "completed"

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [PYTHON, "test.py", "--datasets", "davis", "--gpu", "0"],
            cwd=str(exp_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in proc.stdout:
            print(line, end="")
            lf.write(line)
            lf.flush()

            m_ep = re.search(r"Epoch\s+\|\s+(\d+)", line)
            if m_ep:
                cur_epoch = int(m_ep.group(1))

            rec = parse_record(line, cur_epoch)
            if rec:
                records.append(rec)
                best_ci, best_mse, final = best_records(records)

                if cur_epoch >= 250 and best_ci[3] < 0.914:
                    status = "early_stopped"
                    proc.terminate()
                    break

                if cur_epoch >= 350 and best_ci[3] < 0.917 and best_mse[1] > 0.198:
                    status = "early_stopped"
                    proc.terminate()
                    break

        code = proc.wait()

    best_ci, best_mse, final = best_records(records)

    if status != "early_stopped" and code != 0:
        if records and records[-1][0] >= EPOCHS:
            status = "completed_metric_valid_postprocess_error"
        else:
            status = f"error_{code}"

    label = decision(best_ci, best_mse, final)

    with SUMMARY.open("a", encoding="utf-8") as f:
        f.write(
            f"{now()}\t{task['name']}\tfold={FOLD}\t{status}\t"
            f"{best_ci[3]}\t{best_ci[0]}\t{best_ci[1]}\t"
            f"{best_mse[1]}\t{best_mse[3]}\t{best_mse[0]}\t"
            f"{final[0]}\t{final[1]}\t{final[3]}\t{label}\t{log_path}\n"
        )

    print(f"[{now()}] Finished {task['name']}: {status}")
    print(
        f"[{now()}] best_ci={best_ci[3]}, mse_at_best_ci={best_ci[1]}, "
        f"best_mse={best_mse[1]}, ci_at_best_mse={best_mse[3]}, "
        f"final_ci={final[3]}, final_mse={final[1]}"
    )
    print(f"[{now()}] decision = {label}")


def main():
    SUMMARY.write_text(
        "time\texperiment\tfold\tstatus\tbest_ci\tbest_ci_epoch\tmse_at_best_ci\t"
        "best_mse\tci_at_best_mse\tbest_mse_epoch\tfinal_epoch\tfinal_mse\tfinal_ci\tdecision\tlog\n",
        encoding="utf-8",
    )

    for task in TASKS:
        if not task["dir"].exists():
            raise RuntimeError(f"Experiment directory not found: {task['dir']}")
        patch_train_py(task["dir"])

    for task in TASKS:
        run_one(task)

    print("\n========== Finished ==========")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()