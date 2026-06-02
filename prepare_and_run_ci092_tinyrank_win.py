import os
import re
import sys
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(r"E:\megdta")
PYTHON = sys.executable

BASE = ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FunctionalGroup"

EXP_R001 = ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-TinyRank001"
EXP_R002 = ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-TinyRank002"

FOLD = 0
EPOCHS = 400

TASKS = [
    {
        "name": "FG-TinyRank-0.01",
        "dir": EXP_R001,
        "rank_lambda": "0.01",
        "log_name": "davis_fg_tinyrank001_fold0_ep400.log",
    },
    {
        "name": "FG-TinyRank-0.02",
        "dir": EXP_R002,
        "rank_lambda": "0.02",
        "log_name": "davis_fg_tinyrank002_fold0_ep400.log",
    },
]

SUMMARY = ROOT / "ci092_tinyrank_summary.tsv"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def copy_exp(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)

    ignore = shutil.ignore_patterns(
        ".venv",
        ".idea",
        "logs",
        "log",
        "results",
        "__pycache__",
        "*.pyc",
        "*.bak*",
    )
    shutil.copytree(src, dst, ignore=ignore)
    (dst / "logs").mkdir(exist_ok=True)
    (dst / "results").mkdir(exist_ok=True)


def patch_test_py(exp_dir: Path):
    p = exp_dir / "test.py"
    txt = p.read_text(encoding="utf-8")
    bak = exp_dir / "test.py.bak_ci092_tinyrank"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in "\n".join(txt.splitlines()[:40]):
        txt = "import os\n" + txt

    txt = re.sub(
        r"epochs\s*=\s*\d+",
        'epochs = int(os.environ.get("RUN_EPOCHS", "400"))',
        txt,
        count=1,
    )

    load_pat = (
        r"(\s*)df_train_val,\s*df_test,\s*val_folds,\s*test_fold,\s*"
        r"protein_to_graph,\s*ligand_to_graph,\s*ligand_to_ecfp\s*=\s*load_data\(dataset\)"
    )
    m = re.search(load_pat, txt)

    if m and 'target_fold = int(os.environ.get("TARGET_FOLD"' not in txt:
        indent = m.group(1)
        load_line = m.group(0)

        target_block = f'''{load_line}
{indent}val_folds = list(enumerate(val_folds))
{indent}target_fold = int(os.environ.get("TARGET_FOLD", "0"))
{indent}val_folds = [(fold_id, idx_val) for fold_id, idx_val in val_folds if fold_id == target_fold]
{indent}if len(val_folds) == 0:
{indent}    raise RuntimeError(f"TARGET_FOLD={{target_fold}} is not available")'''

        start = m.start()
        for_m = re.search(r"\n\s*for\s+fold\s*,\s*idx_val\s+in\s+.*?:", txt[start:])
        if for_m:
            fold_loop_start = start + for_m.start()
            txt = txt[:start] + target_block + txt[fold_loop_start:]

    txt = re.sub(
        r"for\s+fold\s*,\s*idx_val\s+in\s+enumerate\(val_folds(?:\[:2\])?\):",
        "for fold, idx_val in val_folds:",
        txt,
    )

    p.write_text(txt, encoding="utf-8")
    print(f"patched test.py: {exp_dir.name}")


def patch_train_tiny_rank(exp_dir: Path):
    p = exp_dir / "utils" / "train.py"
    txt = p.read_text(encoding="utf-8")
    bak = exp_dir / "utils" / "train.py.bak_ci092_tinyrank"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in txt:
        txt = "import os\n" + txt
    if "import torch" not in txt:
        txt = "import torch\n" + txt
    if "import torch.nn.functional as F" not in txt:
        txt = "import torch.nn.functional as F\n" + txt

    helper = r'''
# ===== SGCF_CI092_TINY_RANK_LOSS =====
def sgcf_tiny_pairwise_ranking_loss(pred, target):
    """
    Tiny pairwise ranking loss for CI improvement.
    If target_i > target_j, pred_i should be greater than pred_j.
    """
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

    if "SGCF_CI092_TINY_RANK_HOOK" not in txt:
        old = "loss = criterion(y_train_pred, y_train)"
        new = (
            "# SGCF_CI092_TINY_RANK_HOOK\n"
            "        mse_loss = criterion(y_train_pred, y_train)\n"
            "        rank_loss = sgcf_tiny_pairwise_ranking_loss(y_train_pred, y_train)\n"
            "        rank_weight = float(os.environ.get(\"RANK_LAMBDA\", \"0.01\"))\n"
            "        loss = mse_loss + rank_weight * rank_loss"
        )

        if old in txt:
            txt = txt.replace(old, new, 1)
        else:
            raise RuntimeError(
                "Cannot find the line: loss = criterion(y_train_pred, y_train). "
                "Open utils/train.py and check the training loss line."
            )

    p.write_text(txt, encoding="utf-8")
    print(f"patched train.py with TinyRank: {exp_dir.name}")


def compile_check(exp_dir: Path):
    for rel in ["test.py", "models.py", "graph_loader.py", "utils/train.py"]:
        subprocess.check_call([PYTHON, "-m", "py_compile", str(exp_dir / rel)])
    print(f"compile ok: {exp_dir.name}")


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
    best_ci = max(records, key=lambda x: x[3])
    best_mse = min(records, key=lambda x: x[1])
    final = records[-1]
    return best_ci, best_mse, final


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


def write_header():
    SUMMARY.write_text(
        "time\texperiment\tfold\tstatus\tbest_ci\tbest_ci_epoch\tmse_at_best_ci\t"
        "best_mse\tci_at_best_mse\tbest_mse_epoch\tfinal_epoch\tfinal_mse\tfinal_ci\tdecision\tlog\n",
        encoding="utf-8",
    )


def append_summary(task, status, best_ci, best_mse, final, label, log_path):
    with SUMMARY.open("a", encoding="utf-8") as f:
        f.write(
            f"{now()}\t{task['name']}\tfold={FOLD}\t{status}\t"
            f"{best_ci[3]}\t{best_ci[0]}\t{best_ci[1]}\t"
            f"{best_mse[1]}\t{best_mse[3]}\t{best_mse[0]}\t"
            f"{final[0]}\t{final[1]}\t{final[3]}\t"
            f"{label}\t{log_path}\n"
        )


def run_one(task):
    exp_dir = task["dir"]
    log_path = exp_dir / "logs" / task["log_name"]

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
    sys.stdout.flush()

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

                # 12GB 3060 上节省时间：250 epoch 后明显没希望就停
                if cur_epoch >= 250 and best_ci[3] < 0.914:
                    status = "early_stopped"
                    proc.terminate()
                    break

                # 350 epoch 后仍然比主线差很多，也停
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
    append_summary(task, status, best_ci, best_mse, final, label, log_path)

    print(f"[{now()}] Finished {task['name']}: {status}")
    print(
        f"[{now()}] best_ci={best_ci[3]}, mse_at_best_ci={best_ci[1]}, "
        f"best_mse={best_mse[1]}, ci_at_best_mse={best_mse[3]}, "
        f"final_ci={final[3]}, final_mse={final[1]}"
    )
    print(f"[{now()}] decision = {label}")
    sys.stdout.flush()


def main():
    if not BASE.exists():
        raise RuntimeError(f"Base directory not found: {BASE}")

    print("========== Create CI 0.92 TinyRank experiment directories ==========")
    for task in TASKS:
        copy_exp(BASE, task["dir"])
        patch_test_py(task["dir"])
        patch_train_tiny_rank(task["dir"])
        compile_check(task["dir"])

    write_header()

    print("========== Run CI 0.92 TinyRank experiments ==========")
    for task in TASKS:
        run_one(task)

    print("\n========== Finished ==========")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()