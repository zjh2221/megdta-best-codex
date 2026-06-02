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
EXP = ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-SeqGraphGuidedFusion"

FOLD = 0
EPOCHS = 400
BETA = "0.20"

SUMMARY = ROOT / "seqgraph_guided_fusion_3060_summary.tsv"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def copy_exp(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)

    ignore = shutil.ignore_patterns(
        ".venv",
        ".idea",
        "logs",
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

    bak = exp_dir / "test.py.bak_seqgraph_3060"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in "\n".join(txt.splitlines()[:60]):
        txt = "import os\n" + txt

    txt = re.sub(
        r"epochs\s*=\s*\d+",
        'epochs = int(os.environ.get("RUN_EPOCHS", "300"))',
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


def patch_models_seqgraph_guided_fusion(exp_dir: Path):
    p = exp_dir / "models.py"
    txt = p.read_text(encoding="utf-8")

    bak = exp_dir / "models.py.bak_seqgraph_guided_fusion"
    if not bak.exists():
        shutil.copyfile(p, bak)

    first_lines = "\n".join(txt.splitlines()[:80])
    if "import os" not in first_lines:
        txt = "import os\n" + txt
    if "import torch" not in first_lines and not re.search(r"^\s*import torch\s*$", txt, flags=re.M):
        txt = "import torch\n" + txt
    if "import torch.nn.functional as F" not in txt:
        txt = "import torch.nn.functional as F\n" + txt

    marker = "# SGCF_SEQGRAPH_GUIDED_FUSION"
    if marker in txt:
        print("SeqGraph Guided Fusion already exists.")
        p.write_text(txt, encoding="utf-8")
        return

    pattern = re.compile(
        r"(\s*)lstm_output\s*=\s*self\.protein_ms_sg\(\s*proteins_series\s*,\s*esm2_features\s*,\s*prot_graph_out\s*\)"
    )

    def repl(m):
        indent = m.group(1)
        line = m.group(0)
        return (
            f"{line}\n"
            f"{indent}# SGCF_SEQGRAPH_GUIDED_FUSION\n"
            f"{indent}# Sequence/ESM-enhanced protein representation guides graph-structure residual fusion.\n"
            f"{indent}_sg_beta = float(os.environ.get(\"SEQGRAPH_BETA\", \"0.20\"))\n"
            f"{indent}if hasattr(lstm_output, \"shape\") and hasattr(prot_graph_out, \"shape\") and lstm_output.shape == prot_graph_out.shape:\n"
            f"{indent}    _sg_seq_norm = F.normalize(lstm_output, p=2, dim=-1)\n"
            f"{indent}    _sg_graph_norm = F.normalize(prot_graph_out, p=2, dim=-1)\n"
            f"{indent}    _sg_gate = torch.sigmoid((_sg_seq_norm * _sg_graph_norm).sum(dim=-1, keepdim=True))\n"
            f"{indent}    lstm_output = F.layer_norm(lstm_output + _sg_beta * _sg_gate * prot_graph_out, lstm_output.shape[1:])"
        )

    txt2, n = pattern.subn(repl, txt, count=1)

    if n == 0:
        pattern2 = re.compile(r"(\s*)lstm_output\s*=\s*self\.protein_ms_sg\([^\n]+\)")
        txt2, n = pattern2.subn(repl, txt, count=1)

    if n == 0:
        raise RuntimeError(
            "Cannot find the protein_ms_sg forward line in models.py. "
            "Search for 'protein_ms_sg' manually and patch after that line."
        )

    p.write_text(txt2, encoding="utf-8")
    print(f"patched models.py with SeqGraph Guided Fusion, changed lines: {n}")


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
    if best_ci[3] >= 0.918 and best_ci[1] <= 0.193:
        return "candidate_run_fold1"
    if best_mse[1] is not None and best_mse[1] <= 0.188 and best_mse[3] >= 0.912:
        return "mse_candidate"
    return "drop"


def append_summary(status, best_ci, best_mse, final, label, log_path):
    SUMMARY.write_text(
        "time\texperiment\tfold\tstatus\tbest_ci\tbest_ci_epoch\tmse_at_best_ci\t"
        "best_mse\tbest_mse_epoch\tci_at_best_mse\tfinal_epoch\tfinal_mse\tfinal_ci\tdecision\tlog\n"
        f"{now()}\tFG-SeqGraphGuidedFusion\tfold={FOLD}\t{status}\t"
        f"{best_ci[3]}\t{best_ci[0]}\t{best_ci[1]}\t"
        f"{best_mse[1]}\t{best_mse[0]}\t{best_mse[3]}\t"
        f"{final[0]}\t{final[1]}\t{final[3]}\t"
        f"{label}\t{log_path}\n",
        encoding="utf-8",
    )


def run_one():
    log_path = EXP / "logs" / f"davis_fg_seqgraph_guided_fusion_fold{FOLD}_ep{EPOCHS}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["TARGET_FOLD"] = str(FOLD)
    env["RUN_EPOCHS"] = str(EPOCHS)
    env["DRUG_SUBSTRUCT_MODE"] = "fg"
    env["DRUG_SUBSTRUCT_ALPHA"] = "0.50"
    env["DRUG_VIRTUAL_NODE"] = "0"
    env["SEQGRAPH_BETA"] = BETA

    print(f"\n========== Start FG-SeqGraphGuidedFusion | fold={FOLD} | epochs={EPOCHS} ==========")
    print(f"[{now()}] cwd = {EXP}")
    print(f"[{now()}] log = {log_path}")
    print(f"[{now()}] SEQGRAPH_BETA = {BETA}")

    records = []
    cur_epoch = None
    status = "completed"

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [PYTHON, "test.py", "--datasets", "davis", "--gpu", "0"],
            cwd=str(EXP),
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

                if cur_epoch >= 180 and best_ci[3] < 0.905 and best_mse[1] > 0.220:
                    status = "early_stopped_bad"
                    proc.terminate()
                    break

                if cur_epoch >= 250 and best_ci[3] < 0.914 and best_mse[1] > 0.205:
                    status = "early_stopped_no_gain"
                    proc.terminate()
                    break

        code = proc.wait()

    best_ci, best_mse, final = best_records(records)

    if status == "completed" and code != 0:
        if records and records[-1][0] >= EPOCHS:
            status = "completed_metric_valid_postprocess_error"
        else:
            status = f"error_{code}"

    label = decision(best_ci, best_mse, final)
    append_summary(status, best_ci, best_mse, final, label, log_path)

    print(f"[{now()}] Finished FG-SeqGraphGuidedFusion: {status}")
    print(
        f"[{now()}] best_ci={best_ci[3]}, mse_at_best_ci={best_ci[1]}, "
        f"best_mse={best_mse[1]}, ci_at_best_mse={best_mse[3]}, "
        f"final_ci={final[3]}, final_mse={final[1]}"
    )
    print(f"[{now()}] decision = {label}")
    print(f"[{now()}] summary = {SUMMARY}")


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

    print("========== Create and patch SeqGraph Guided Fusion experiment ==========")
    copy_exp(BASE, EXP)
    patch_test_py(EXP)
    patch_models_seqgraph_guided_fusion(EXP)
    compile_check(EXP)

    print("========== Run experiment ==========")
    run_one()


if __name__ == "__main__":
    main()
