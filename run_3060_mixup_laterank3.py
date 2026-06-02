import os
import re
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(r"E:\megdta")
PYTHON = r"D:\anaconda\envs\megdta3060\python.exe"
BASE = ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FunctionalGroup"
FOLD = 0
EPOCHS = 400

TASKS = [
    {
        "name": "Mixup-LateTinyRank-0003",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-MixupLateRank003",
        "log_name": "davis_fg_mixup_laterank003_fold0_ep400.log",
        "env": {"BATCH_SIZE":"128", "LR":"0.0001", "MIXUP_ALPHA":"0.20", "MIXUP_WEIGHT":"0.20", "MIXUP_DELTA":"0.50", "MIXUP_START":"30", "RANK_START":"200", "RANK_LAMBDA":"0.003", "RANK_MARGIN":"0.05", "RANK_MIN_DIFF":"0.50"},
    },
    {
        "name": "Mixup-LateTinyRank-0005",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-MixupLateRank005",
        "log_name": "davis_fg_mixup_laterank005_fold0_ep400.log",
        "env": {"BATCH_SIZE":"128", "LR":"0.0001", "MIXUP_ALPHA":"0.20", "MIXUP_WEIGHT":"0.20", "MIXUP_DELTA":"0.50", "MIXUP_START":"30", "RANK_START":"200", "RANK_LAMBDA":"0.005", "RANK_MARGIN":"0.05", "RANK_MIN_DIFF":"0.50"},
    },
    {
        "name": "Mixup-B64-LRhalf",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-Mixup-B64-LRhalf",
        "log_name": "davis_fg_mixup_b64_lrhalf_fold0_ep400.log",
        "env": {"BATCH_SIZE":"64", "LR":"0.00005", "MIXUP_ALPHA":"0.20", "MIXUP_WEIGHT":"0.20", "MIXUP_DELTA":"0.50", "MIXUP_START":"30", "RANK_START":"999999", "RANK_LAMBDA":"0.0", "RANK_MARGIN":"0.05", "RANK_MIN_DIFF":"0.50"},
    },
]

SUMMARY = ROOT / "mixup_laterank3_3060_summary.tsv"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def copy_exp(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    ignore = shutil.ignore_patterns(".venv", ".idea", "logs", "results", "__pycache__", "*.pyc", "*.bak*")
    shutil.copytree(src, dst, ignore=ignore)
    (dst / "logs").mkdir(exist_ok=True)
    (dst / "results").mkdir(exist_ok=True)


def ensure_import_os(txt: str):
    head = "\n".join(txt.splitlines()[:80])
    if "import os" not in head:
        txt = "import os\n" + txt
    return txt


def patch_test_py(exp_dir: Path):
    p = exp_dir / "test.py"
    txt = p.read_text(encoding="utf-8")
    bak = exp_dir / "test.py.bak_mixup_laterank3"
    if not bak.exists():
        shutil.copyfile(p, bak)

    txt = ensure_import_os(txt)
    txt, n_epoch = re.subn(r"epochs\s*=\s*\d+", 'epochs = int(os.environ.get("RUN_EPOCHS", "400"))', txt, count=1)
    txt, n_batch = re.subn(r"batch_size\s*=\s*128", 'batch_size=int(os.environ.get("BATCH_SIZE", "128"))', txt)
    txt, n_lr = re.subn(r"lr\s*=\s*0\.0001", 'lr=float(os.environ.get("LR", "0.0001"))', txt)

    load_pat = (r"(\s*)df_train_val,\s*df_test,\s*val_folds,\s*test_fold,\s*"
                r"protein_to_graph,\s*ligand_to_graph,\s*ligand_to_ecfp\s*=\s*load_data\(dataset\)")
    m = re.search(load_pat, txt)
    if m and 'target_fold = int(os.environ.get("TARGET_FOLD"' not in txt:
        indent = m.group(1)
        load_line = m.group(0)
        target_block = "\n".join([
            load_line,
            f'{indent}val_folds = list(enumerate(val_folds))',
            f'{indent}target_fold = int(os.environ.get("TARGET_FOLD", "0"))',
            f'{indent}val_folds = [(fold_id, idx_val) for fold_id, idx_val in val_folds if fold_id == target_fold]',
            f'{indent}if len(val_folds) == 0:',
            f'{indent}    raise RuntimeError(f"TARGET_FOLD={{target_fold}} is not available")',
        ])
        start = m.start()
        for_m = re.search(r"\n\s*for\s+fold\s*,\s*idx_val\s+in\s+.*?:", txt[start:])
        if for_m:
            fold_loop_start = start + for_m.start()
            txt = txt[:start] + target_block + txt[fold_loop_start:]

    txt = re.sub(r"for\s+fold\s*,\s*idx_val\s+in\s+enumerate\(val_folds(?:\[:2\])?\):", "for fold, idx_val in val_folds:", txt)
    p.write_text(txt, encoding="utf-8")
    print(f"patched test.py: {exp_dir.name} | epoch={n_epoch}, batch={n_batch}, lr={n_lr}")
    if n_batch == 0:
        print("WARNING: no batch_size=128 was patched. If batch size is defined elsewhere, patch manually.")
    if n_lr == 0:
        print("WARNING: no lr=0.0001 was patched. If LR is defined elsewhere, patch manually.")


def patch_train_py_mixup_laterank(exp_dir: Path):
    p = exp_dir / "utils" / "train.py"
    txt = p.read_text(encoding="utf-8")
    bak = exp_dir / "utils" / "train.py.bak_mixup_laterank3"
    if not bak.exists():
        shutil.copyfile(p, bak)
    if "# SGCF_LABEL_NEIGHBOR_MIXUP_LATE_RANK" in txt:
        print("train.py already patched.")
        return
    txt = ensure_import_os(txt)
    if "import torch" not in "\n".join(txt.splitlines()[:100]):
        txt = "import torch\n" + txt
    if "import torch.nn.functional as F" not in txt:
        txt = "import torch.nn.functional as F\n" + txt

    helper = r'''
# SGCF_LABEL_NEIGHBOR_MIXUP_LATE_RANK
_SGCF_EPOCH_COUNTER = 0

def _sgcf_as_1d(t):
    return t.view(-1).float()

def _sgcf_label_neighbor_mixup_loss(y_pred, y_true, criterion):
    global _SGCF_EPOCH_COUNTER
    start_epoch = int(os.environ.get("MIXUP_START", "30"))
    if _SGCF_EPOCH_COUNTER < start_epoch:
        return y_pred.new_tensor(0.0)
    weight = float(os.environ.get("MIXUP_WEIGHT", "0.20"))
    if weight <= 0:
        return y_pred.new_tensor(0.0)
    alpha = float(os.environ.get("MIXUP_ALPHA", "0.20"))
    delta = float(os.environ.get("MIXUP_DELTA", "0.50"))
    yp = _sgcf_as_1d(y_pred)
    yt = _sgcf_as_1d(y_true)
    if yp.numel() < 4:
        return y_pred.new_tensor(0.0)
    idx = torch.argsort(yt)
    yp_s = yp[idx]
    yt_s = yt[idx]
    yp1, yp2 = yp_s[:-1], yp_s[1:]
    yt1, yt2 = yt_s[:-1], yt_s[1:]
    mask = torch.abs(yt2 - yt1) <= delta
    if int(mask.sum().item()) < 2:
        return y_pred.new_tensor(0.0)
    yp1, yp2 = yp1[mask], yp2[mask]
    yt1, yt2 = yt1[mask], yt2[mask]
    try:
        beta = torch.distributions.Beta(alpha, alpha)
        lam = beta.sample((yp1.shape[0],)).to(yp1.device)
    except Exception:
        lam = torch.rand_like(yp1)
    mixed_pred = lam * yp1 + (1.0 - lam) * yp2
    mixed_y = lam * yt1 + (1.0 - lam) * yt2
    return weight * criterion(mixed_pred, mixed_y)


def _sgcf_late_tinyrank_loss(y_pred, y_true):
    global _SGCF_EPOCH_COUNTER
    start_epoch = int(os.environ.get("RANK_START", "200"))
    if _SGCF_EPOCH_COUNTER < start_epoch:
        return y_pred.new_tensor(0.0)
    lam = float(os.environ.get("RANK_LAMBDA", "0.0"))
    if lam <= 0:
        return y_pred.new_tensor(0.0)
    margin = float(os.environ.get("RANK_MARGIN", "0.05"))
    min_diff = float(os.environ.get("RANK_MIN_DIFF", "0.50"))
    yp = _sgcf_as_1d(y_pred)
    yt = _sgcf_as_1d(y_true)
    n = yp.numel()
    if n < 8:
        return y_pred.new_tensor(0.0)
    idx = torch.argsort(yt)
    half = n // 2
    low = idx[:half]
    high = idx[-half:]
    y_low = yt[low]
    y_high = yt[high]
    p_low = yp[low]
    p_high = yp[high]
    mask = (y_high - y_low) >= min_diff
    if int(mask.sum().item()) < 2:
        return y_pred.new_tensor(0.0)
    rank_loss = F.relu(margin - (p_high[mask] - p_low[mask])).mean()
    return lam * rank_loss
# SGCF_LABEL_NEIGHBOR_MIXUP_LATE_RANK_END

'''
    txt = helper + txt
    txt, n_inc = re.subn(r"(def\s+train\s*\([^\)]*\):\s*\n)", r"\1    global _SGCF_EPOCH_COUNTER\n    _SGCF_EPOCH_COUNTER += 1\n", txt, count=1)
    pat = r"(\s*)train_loss\s*=\s*criterion\(\s*y_train_pred\s*,\s*y_train\s*\)"
    repl = (r"\1_base_loss = criterion(y_train_pred, y_train)\n"
            r"\1_mixup_loss = _sgcf_label_neighbor_mixup_loss(y_train_pred, y_train, criterion)\n"
            r"\1_rank_loss = _sgcf_late_tinyrank_loss(y_train_pred, y_train)\n"
            r"\1train_loss = _base_loss + _mixup_loss + _rank_loss")
    txt, n_loss = re.subn(pat, repl, txt, count=1)
    if n_inc == 0:
        raise RuntimeError("Cannot find def train(...) to insert epoch counter.")
    if n_loss == 0:
        pat2 = r"(\s*)loss\s*=\s*criterion\(\s*y_train_pred\s*,\s*y_train\s*\)"
        repl2 = (r"\1_base_loss = criterion(y_train_pred, y_train)\n"
                 r"\1_mixup_loss = _sgcf_label_neighbor_mixup_loss(y_train_pred, y_train, criterion)\n"
                 r"\1_rank_loss = _sgcf_late_tinyrank_loss(y_train_pred, y_train)\n"
                 r"\1loss = _base_loss + _mixup_loss + _rank_loss")
        txt, n_loss2 = re.subn(pat2, repl2, txt, count=1)
        if n_loss2 == 0:
            raise RuntimeError("Cannot find train_loss/loss = criterion(y_train_pred, y_train) in train.py")
    p.write_text(txt, encoding="utf-8")
    print(f"patched train.py with Label-neighbor Mixup + LateTinyRank: {exp_dir.name}")


def compile_check(exp_dir: Path):
    for rel in ["test.py", "models.py", "graph_loader.py", "utils/train.py"]:
        subprocess.check_call([PYTHON, "-m", "py_compile", str(exp_dir / rel)])
    print(f"compile ok: {exp_dir.name}")


def parse_record(line, cur_epoch):
    m = re.search(r"Test\s+\|\s+\{'mse':\s*([0-9.]+),\s*'rm2':\s*([0-9.]+),\s*'ci':\s*([0-9.]+)\}", line)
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
    if best_mse[1] is not None and best_mse[1] <= 0.185 and best_mse[3] >= 0.915:
        return "mse_hit_0185"
    if best_mse[1] is not None and best_mse[1] <= 0.188 and best_mse[3] >= 0.915:
        return "mse_candidate"
    if best_ci[3] >= 0.918 and best_ci[1] <= 0.193:
        return "candidate"
    return "drop"


def write_header():
    SUMMARY.write_text("time\texperiment\tfold\tstatus\tbest_ci\tbest_ci_epoch\tmse_at_best_ci\tbest_mse\tbest_mse_epoch\tci_at_best_mse\tfinal_epoch\tfinal_mse\tfinal_ci\tdecision\tlog\n", encoding="utf-8")


def append_summary(task, status, best_ci, best_mse, final, label, log_path):
    with SUMMARY.open("a", encoding="utf-8") as f:
        f.write(f"{now()}\t{task['name']}\tfold={FOLD}\t{status}\t{best_ci[3]}\t{best_ci[0]}\t{best_ci[1]}\t{best_mse[1]}\t{best_mse[0]}\t{best_mse[3]}\t{final[0]}\t{final[1]}\t{final[3]}\t{label}\t{log_path}\n")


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
    for k, v in task.get("env", {}).items():
        env[k] = v
    print(f"\n========== Start {task['name']} | fold={FOLD} | epochs={EPOCHS} ==========")
    print(f"[{now()}] cwd = {exp_dir}")
    print(f"[{now()}] log = {log_path}")
    print(f"[{now()}] env = {task.get('env', {})}")
    records = []
    cur_epoch = None
    status = "completed"
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen([PYTHON, "test.py", "--datasets", "davis", "--gpu", "0"], cwd=str(exp_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
    print(f"[{now()}] best_ci={best_ci[3]}, mse_at_best_ci={best_ci[1]}, best_mse={best_mse[1]}, ci_at_best_mse={best_mse[3]}, final_ci={final[3]}, final_mse={final[1]}")
    print(f"[{now()}] decision = {label}")


def main():
    if not Path(PYTHON).exists():
        raise RuntimeError(f"Python not found: {PYTHON}")
    if not BASE.exists():
        raise RuntimeError(f"Base directory not found: {BASE}")
    print("========== Check environment ==========")
    subprocess.check_call([PYTHON, "-c", "import torch, torch_geometric, rdkit; print('torch:', torch.__version__, torch.cuda.is_available()); print('pyg:', torch_geometric.__version__); print('rdkit:', rdkit.__version__)"])
    print("========== Create and patch experiments ==========")
    for task in TASKS:
        copy_exp(BASE, task["dir"])
        patch_test_py(task["dir"])
        patch_train_py_mixup_laterank(task["dir"])
        compile_check(task["dir"])
    write_header()
    print("========== Run 3 experiments sequentially ==========")
    for task in TASKS:
        run_one(task)
    print("\n========== Finished ==========")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()
