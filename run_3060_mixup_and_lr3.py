# -*- coding: utf-8 -*-
"""
Run 3 Davis fold experiments sequentially on RTX 3060 / Windows:
1) Label-neighbor Mixup fold1, batch=128, lr=default, 400 epochs
2) Label-neighbor Mixup fold0, batch=64, lr=0.5x default, 400 epochs
3) Current mainline fold0, batch=64, lr=0.5x default, 400 epochs

Run with:
D:\\anaconda\\envs\\megdta3060\\python.exe E:\\megdta\\MEGDTA-MS-SGProtein-CrossFeature-FunctionalGroup\\run_3060_mixup_and_lr3.py
"""

import os
import re
import sys
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(r"E:\megdta")
PYTHON = r"D:\anaconda\envs\megdta3060\python.exe"
BASE = ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FunctionalGroup"

EPOCHS = 400
SUMMARY = ROOT / "mixup_lr3_3060_summary.tsv"

TASKS = [
    {
        "name": "FG-LabelNeighborMixup-fold1-b128-lr1.0",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-LabelNeighborMixup-Fold1",
        "fold": 1,
        "batch_size": 128,
        "lr_scale": 1.0,
        "use_mixup": True,
        "log_name": "davis_fg_label_neighbor_mixup_fold1_b128_lr1_ep400.log",
    },
    {
        "name": "FG-LabelNeighborMixup-fold0-b64-lr0.5",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-LabelNeighborMixup-B64-LRhalf",
        "fold": 0,
        "batch_size": 64,
        "lr_scale": 0.5,
        "use_mixup": True,
        "log_name": "davis_fg_label_neighbor_mixup_fold0_b64_lrhalf_ep400.log",
    },
    {
        "name": "FG-Mainline-fold0-b64-lr0.5",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-Mainline-B64-LRhalf",
        "fold": 0,
        "batch_size": 64,
        "lr_scale": 0.5,
        "use_mixup": False,
        "log_name": "davis_fg_mainline_fold0_b64_lrhalf_ep400.log",
    },
]


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def copy_exp(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    ignore = shutil.ignore_patterns(
        ".venv", ".idea", "logs", "results", "__pycache__", "*.pyc", "*.bak*"
    )
    shutil.copytree(src, dst, ignore=ignore)
    (dst / "logs").mkdir(exist_ok=True)
    (dst / "results").mkdir(exist_ok=True)


def patch_test_py(exp_dir: Path):
    p = exp_dir / "test.py"
    txt = p.read_text(encoding="utf-8")
    bak = exp_dir / "test.py.bak_mixup_lr3_3060"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in "\n".join(txt.splitlines()[:60]):
        txt = "import os\n" + txt

    # Epochs from environment
    txt = re.sub(
        r"epochs\s*=\s*\d+",
        'epochs = int(os.environ.get("RUN_EPOCHS", "400"))',
        txt,
        count=1,
    )

    # Batch size from environment: replace explicit batch_size=128 in DataLoaders.
    txt = re.sub(
        r"batch_size\s*=\s*128",
        'batch_size=int(os.environ.get("BATCH_SIZE", "128"))',
        txt,
    )

    # LR scale: patch Adam optimizer lr argument if present.
    # Examples handled:
    # optimizer = torch.optim.Adam(model_copy.parameters(), lr=lr)
    # optimizer = optim.Adam(model_copy.parameters(), lr=params.lr, weight_decay=...)
    lr_pat = re.compile(r"((?:torch\.optim|optim)\.Adam\([^\n]*?lr\s*=\s*)([^,\)\n]+)")

    def lr_repl(m):
        expr = m.group(2).strip()
        if "LR_SCALE" in expr:
            return m.group(0)
        return f'{m.group(1)}(({expr}) * float(os.environ.get("LR_SCALE", "1.0")))'

    txt, n_lr = lr_pat.subn(lr_repl, txt)
    if n_lr == 0:
        print(f"[WARN] Could not find Adam lr=... in {p}; LR_SCALE may not be applied.")

    # Restrict to TARGET_FOLD.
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
    print(f"patched test.py: {exp_dir.name}; lr_patch_count={n_lr}")


def patch_train_py_label_neighbor_mixup(exp_dir: Path):
    p = exp_dir / "utils" / "train.py"
    txt = p.read_text(encoding="utf-8")
    bak = exp_dir / "utils" / "train.py.bak_label_neighbor_mixup_lr3"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in txt:
        txt = "import os\n" + txt
    if "import torch" not in txt:
        txt = "import torch\n" + txt
    if "import torch.nn.functional as F" not in txt:
        txt = "import torch.nn.functional as F\n" + txt

    helper = r'''
# ===== SGCF_LABEL_NEIGHBOR_MIXUP =====
_SGCF_MIXUP_EPOCH = 0

def _sgcf_label_neighbor_mixup_loss(pred, target, criterion, current_epoch):
    """
    Prediction-level label-neighbor Mixup.
    Sort samples by label within each batch, pair adjacent samples, and only mix pairs
    whose label gap <= MIXUP_LABEL_DELTA.
    """
    if os.environ.get("LABEL_NEIGHBOR_MIXUP", "0") != "1":
        return pred.sum() * 0.0

    start_epoch = int(os.environ.get("MIXUP_START_EPOCH", "30"))
    if current_epoch < start_epoch:
        return pred.sum() * 0.0

    alpha = float(os.environ.get("MIXUP_ALPHA", "0.20"))
    delta = float(os.environ.get("MIXUP_LABEL_DELTA", "0.50"))

    pred = pred.view(-1)
    target = target.view(-1)
    n = target.numel()
    if n < 2:
        return pred.sum() * 0.0

    order = torch.argsort(target)
    pred_s = pred[order]
    target_s = target[order]

    p1 = pred_s[:-1]
    p2 = pred_s[1:]
    y1 = target_s[:-1]
    y2 = target_s[1:]

    mask = torch.abs(y1 - y2) <= delta
    if mask.sum() == 0:
        return pred.sum() * 0.0

    p1, p2, y1, y2 = p1[mask], p2[mask], y1[mask], y2[mask]

    if alpha > 0:
        beta = torch.distributions.Beta(
            torch.tensor(alpha, device=pred.device),
            torch.tensor(alpha, device=pred.device)
        )
        lam = beta.sample((p1.numel(),)).to(pred.device)
    else:
        lam = torch.full_like(p1, 0.5)

    mixed_pred = lam * p1 + (1.0 - lam) * p2
    mixed_y = lam * y1 + (1.0 - lam) * y2
    return criterion(mixed_pred.view(-1), mixed_y.view(-1))
# ===== END SGCF_LABEL_NEIGHBOR_MIXUP =====

'''

    if "def _sgcf_label_neighbor_mixup_loss" not in txt:
        idx = txt.find("def train(")
        if idx == -1:
            raise RuntimeError(f"Cannot find def train in {p}")
        txt = txt[:idx] + helper + txt[idx:]

    # Insert epoch counter at the beginning of train().
    if "SGCF_MIXUP_EPOCH_COUNTER" not in txt:
        pattern = re.compile(r"def train\(([^\)]*)\):\n")
        def repl(m):
            return (
                m.group(0)
                + "    # SGCF_MIXUP_EPOCH_COUNTER\n"
                + "    global _SGCF_MIXUP_EPOCH\n"
                + "    _SGCF_MIXUP_EPOCH += 1\n"
                + "    _sgcf_current_epoch = _SGCF_MIXUP_EPOCH\n"
            )
        txt, n = pattern.subn(repl, txt, count=1)
        if n == 0:
            raise RuntimeError(f"Cannot patch epoch counter in {p}")

    # Patch loss line safely. Preserve original variable name: train_loss or loss.
    if "SGCF_LABEL_NEIGHBOR_MIXUP_HOOK" not in txt:
        loss_pat = re.compile(
            r"^(\s*)(train_loss|loss)\s*=\s*criterion\(\s*y_train_pred\s*,\s*y_train\s*\)",
            re.M,
        )
        def loss_repl(m):
            indent = m.group(1)
            var = m.group(2)
            return (
                f"{indent}# SGCF_LABEL_NEIGHBOR_MIXUP_HOOK\n"
                f"{indent}_sgcf_base_loss = criterion(y_train_pred, y_train)\n"
                f"{indent}_sgcf_mix_loss = _sgcf_label_neighbor_mixup_loss(y_train_pred, y_train, criterion, _sgcf_current_epoch)\n"
                f"{indent}_sgcf_mix_weight = float(os.environ.get(\"MIXUP_WEIGHT\", \"0.20\"))\n"
                f"{indent}{var} = _sgcf_base_loss + _sgcf_mix_weight * _sgcf_mix_loss"
            )
        txt, n = loss_pat.subn(loss_repl, txt, count=1)
        if n == 0:
            raise RuntimeError(
                f"Cannot find train_loss/loss = criterion(y_train_pred, y_train) in {p}"
            )

    p.write_text(txt, encoding="utf-8")
    print(f"patched utils/train.py with Label-neighbor Mixup: {exp_dir.name}")


def compile_check(exp_dir: Path):
    for rel in ["test.py", "models.py", "graph_loader.py", "utils/train.py"]:
        subprocess.check_call([PYTHON, "-m", "py_compile", str(exp_dir / rel)])
    print(f"compile ok: {exp_dir.name}")


def prepare_task(task):
    copy_exp(BASE, task["dir"])
    patch_test_py(task["dir"])
    if task["use_mixup"]:
        patch_train_py_label_neighbor_mixup(task["dir"])
    compile_check(task["dir"])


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
        return "hit_092"
    if best_ci[3] >= 0.918 and best_ci[1] <= 0.193:
        return "candidate"
    if best_mse[1] is not None and best_mse[1] <= 0.188 and best_mse[3] >= 0.912:
        return "mse_candidate"
    return "drop"


def write_header():
    SUMMARY.write_text(
        "time\texperiment\tfold\tbatch_size\tlr_scale\tmixup\tstatus\t"
        "best_ci\tbest_ci_epoch\tmse_at_best_ci\tbest_mse\tbest_mse_epoch\tci_at_best_mse\t"
        "final_epoch\tfinal_mse\tfinal_ci\tdecision\tlog\n",
        encoding="utf-8",
    )


def append_summary(task, status, best_ci, best_mse, final, label, log_path):
    with SUMMARY.open("a", encoding="utf-8") as f:
        f.write(
            f"{now()}\t{task['name']}\t{task['fold']}\t{task['batch_size']}\t{task['lr_scale']}\t{task['use_mixup']}\t{status}\t"
            f"{best_ci[3]}\t{best_ci[0]}\t{best_ci[1]}\t"
            f"{best_mse[1]}\t{best_mse[0]}\t{best_mse[3]}\t"
            f"{final[0]}\t{final[1]}\t{final[3]}\t{label}\t{log_path}\n"
        )


def run_one(task):
    exp_dir = task["dir"]
    log_path = exp_dir / "logs" / task["log_name"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["TARGET_FOLD"] = str(task["fold"])
    env["RUN_EPOCHS"] = str(EPOCHS)
    env["BATCH_SIZE"] = str(task["batch_size"])
    env["LR_SCALE"] = str(task["lr_scale"])

    # Current strongest FunctionalGroup setting.
    env["DRUG_SUBSTRUCT_MODE"] = "fg"
    env["DRUG_SUBSTRUCT_ALPHA"] = "0.50"
    env["DRUG_VIRTUAL_NODE"] = "0"

    if task["use_mixup"]:
        env["LABEL_NEIGHBOR_MIXUP"] = "1"
        env["MIXUP_ALPHA"] = "0.20"
        env["MIXUP_WEIGHT"] = "0.20"
        env["MIXUP_LABEL_DELTA"] = "0.50"
        env["MIXUP_START_EPOCH"] = "30"
    else:
        env["LABEL_NEIGHBOR_MIXUP"] = "0"

    print(f"\n========== Start {task['name']} | fold={task['fold']} | epochs={EPOCHS} ==========")
    print(f"[{now()}] cwd = {exp_dir}")
    print(f"[{now()}] log = {log_path}")
    print(f"[{now()}] batch_size={task['batch_size']}, lr_scale={task['lr_scale']}, mixup={task['use_mixup']}")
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

        code = proc.wait()

    best_ci, best_mse, final = best_records(records)
    if code != 0:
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
    if not Path(PYTHON).exists():
        raise RuntimeError(f"Python not found: {PYTHON}")
    if not BASE.exists():
        raise RuntimeError(f"Base directory not found: {BASE}")

    print("========== Check environment ==========")
    subprocess.check_call([
        PYTHON,
        "-c",
        "import torch, torch_geometric, rdkit; "
        "print('torch:', torch.__version__, torch.cuda.is_available()); "
        "print('pyg:', torch_geometric.__version__); "
        "print('rdkit:', rdkit.__version__)"
    ])

    print("========== Create and patch 3 experiments ==========")
    for task in TASKS:
        prepare_task(task)

    write_header()

    print("========== Run 3 experiments sequentially ==========")
    for task in TASKS:
        run_one(task)

    print("\n========== Finished ==========")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()
