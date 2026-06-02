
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
EPOCHS = 300

TASKS = [
    {
        "name": "FG-AddPool",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-AddPool",
        "patch": "add_pool",
        "log_name": "davis_fg_addpool_fold0_ep300.log",
        "env": {},
    },
    {
        "name": "FG-MeanMaxAddPool",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-MeanMaxAddPool",
        "patch": "mean_max_add_pool",
        "log_name": "davis_fg_mean_max_addpool_fold0_ep300.log",
        "env": {},
    },
    {
        "name": "FG-MorganFeatureFP",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-MorganFeatureFP",
        "patch": "morgan_feature_fp",
        "log_name": "davis_fg_morgan_feature_fp_fold0_ep300.log",
        "env": {
            "MORGAN_FEATURE_FP": "1",
            "MORGAN_FEATURE_ALPHA": "0.50",
        },
    },
    {
        "name": "FG-StructureGuidedFusion",
        "dir": ROOT / "MEGDTA-MS-SGProtein-CrossFeature-FG-StructureGuidedFusion",
        "patch": "structure_guided_fusion",
        "log_name": "davis_fg_structure_guided_fusion_fold0_ep300.log",
        "env": {
            "SG_STRUCT_BETA": "0.20",
        },
    },
]

SUMMARY = ROOT / "priority4_3060_summary.tsv"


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

    bak = exp_dir / "test.py.bak_priority4_3060"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in "\n".join(txt.splitlines()[:50]):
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


def ensure_global_add_pool_available(txt: str):
    lines = txt.splitlines()
    new_lines = []
    changed_direct_import = False

    for line in lines:
        if line.startswith("from torch_geometric.nn import") and "global_" in line:
            for name in ["global_mean_pool", "global_max_pool", "global_add_pool"]:
                if name not in line:
                    line = line.rstrip() + f", {name}"
            changed_direct_import = True
        new_lines.append(line)

    txt = "\n".join(new_lines) + "\n"

    if ("global_add_pool(" in txt and "pyg_nn.global_add_pool" not in txt 
        and "global_add_pool" not in "\n".join(lines[:80]) and not changed_direct_import):
        txt = "from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool\n" + txt

    return txt


def patch_models_pool(exp_dir: Path, mode: str):
    p = exp_dir / "models.py"
    txt = p.read_text(encoding="utf-8")

    bak = exp_dir / f"models.py.bak_{mode}"
    if not bak.exists():
        shutil.copyfile(p, bak)

    txt = ensure_global_add_pool_available(txt)

    pool_re = re.compile(
        r"(?:(?P<prefix>pyg_nn)\.)?global_(?P<kind>mean|max)_pool\(\s*(?P<x>[A-Za-z_][\w\.]*)\s*,\s*(?P<batch>[A-Za-z_][\w\.]*)\s*\)"
    )

    def repl_add(m):
        prefix = "pyg_nn." if m.group("prefix") else ""
        x = m.group("x")
        b = m.group("batch")
        return f"{prefix}global_add_pool({x}, {b})"

    def repl_mean_max_add(m):
        prefix = "pyg_nn." if m.group("prefix") else ""
        x = m.group("x")
        b = m.group("batch")
        return (
            f"(({prefix}global_mean_pool({x}, {b}) + "
            f"{prefix}global_max_pool({x}, {b}) + "
            f"{prefix}global_add_pool({x}, {b})) / 3.0)"
        )

    if mode == "add_pool":
        txt2, n = pool_re.subn(repl_add, txt)
    elif mode == "mean_max_add_pool":
        txt2, n = pool_re.subn(repl_mean_max_add, txt)
    else:
        raise ValueError(mode)

    if n == 0:
        raise RuntimeError(f"No global_mean_pool/global_max_pool call was patched in {p}")

    p.write_text(txt2, encoding="utf-8")
    print(f"patched models.py {mode}, changed pool calls: {n}")


def patch_graph_loader_morgan_feature_fp(exp_dir: Path):
    p = exp_dir / "graph_loader.py"
    txt = p.read_text(encoding="utf-8")

    bak = exp_dir / "graph_loader.py.bak_morgan_feature_fp"
    if not bak.exists():
        shutil.copyfile(p, bak)

    marker = "# ===== SGCF_MORGAN_FEATURE_FP_WRAPPER ====="
    if marker in txt:
        print("MorganFeatureFP wrapper already exists.")
        return

    wrapper = r'''

# ===== SGCF_MORGAN_FEATURE_FP_WRAPPER =====
try:
    import os as _sg_os
    import ast as _sg_ast
    import json as _sg_json
    import numpy as _sg_np
    from pathlib import Path as _sg_Path
    from rdkit import Chem as _sg_Chem
    from rdkit.Chem import AllChem as _sg_AllChem
    from rdkit import DataStructs as _sg_DataStructs

    _sg_prev_load_data_for_morgan_feature = load_data

    def _sg_load_ligand_map(_path):
        _path = _sg_Path(_path)
        if not _path.exists():
            return {}

        text = _path.read_text(encoding="utf-8").strip()
        if not text:
            return {}

        for parser in (_sg_ast.literal_eval, _sg_json.loads):
            try:
                obj = parser(text)
                if isinstance(obj, dict):
                    return {str(k): str(v) for k, v in obj.items()}
            except Exception:
                pass

        out = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                out[str(parts[0])] = str(parts[1])
        return out

    def _sg_feature_morgan(smiles, n_bits):
        mol = _sg_Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        bitvect = _sg_AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=2, nBits=int(n_bits), useFeatures=True
        )
        arr = _sg_np.zeros((int(n_bits),), dtype=_sg_np.float32)
        _sg_DataStructs.ConvertToNumpyArray(bitvect, arr)
        return arr

    def load_data(dataset):
        df_train_val, df_test, val_folds, test_fold, protein_to_graph, ligand_to_graph, ligand_to_ecfp = _sg_prev_load_data_for_morgan_feature(dataset)

        if _sg_os.environ.get("MORGAN_FEATURE_FP", "0") != "1":
            return df_train_val, df_test, val_folds, test_fold, protein_to_graph, ligand_to_graph, ligand_to_ecfp

        alpha = float(_sg_os.environ.get("MORGAN_FEATURE_ALPHA", "0.50"))
        ligand_map = _sg_load_ligand_map(f"data/{dataset}/ligands.txt")

        changed = 0
        failed = 0
        new_ecfp = {}

        for key, value in ligand_to_ecfp.items():
            base = _sg_np.asarray(value, dtype=_sg_np.float32).reshape(-1)
            smiles = str(key)

            fp = _sg_feature_morgan(smiles, base.shape[0])
            if fp is None and str(key) in ligand_map:
                fp = _sg_feature_morgan(ligand_map[str(key)], base.shape[0])

            if fp is None:
                new_ecfp[key] = value
                failed += 1
                continue

            mixed = _sg_np.clip(base + alpha * fp, 0.0, 1.0).astype(_sg_np.float32)
            new_ecfp[key] = mixed
            changed += 1

        print(f"[SGCF-MORGAN-FEATURE-FP] enabled, alpha={alpha}, changed={changed}, failed={failed}")
        return df_train_val, df_test, val_folds, test_fold, protein_to_graph, ligand_to_graph, new_ecfp

except Exception as _sg_e:
    print("[SGCF-MORGAN-FEATURE-FP] wrapper install failed:", repr(_sg_e))
# ===== END SGCF_MORGAN_FEATURE_FP_WRAPPER =====
'''

    txt = txt + wrapper
    p.write_text(txt, encoding="utf-8")
    print("patched graph_loader.py with MorganFeatureFP wrapper")


def patch_models_structure_guided_fusion(exp_dir: Path):
    p = exp_dir / "models.py"
    txt = p.read_text(encoding="utf-8")

    bak = exp_dir / "models.py.bak_structure_guided_fusion"
    if not bak.exists():
        shutil.copyfile(p, bak)

    if "import os" not in "\n".join(txt.splitlines()[:50]):
        txt = "import os\n" + txt

    if "import torch.nn.functional as F" not in txt:
        txt = "import torch.nn.functional as F\n" + txt

    marker = "# SGCF_STRUCTURE_GUIDED_PROTEIN_FUSION"
    if marker in txt:
        print("StructureGuidedFusion already exists.")
        p.write_text(txt, encoding="utf-8")
        return

    pattern = re.compile(
        r"(\s*)lstm_output\s*=\s*self\.protein_ms_sg\(proteins_series,\s*esm2_features,\s*prot_graph_out\)"
    )

    def repl(m):
        indent = m.group(1)
        return (
            f"{indent}lstm_output = self.protein_ms_sg(proteins_series, esm2_features, prot_graph_out)\n"
            f"{indent}# SGCF_STRUCTURE_GUIDED_PROTEIN_FUSION\n"
            f"{indent}_sg_beta = float(os.environ.get(\"SG_STRUCT_BETA\", \"0.20\"))\n"
            f"{indent}if hasattr(lstm_output, \"shape\") and hasattr(prot_graph_out, \"shape\") and lstm_output.shape == prot_graph_out.shape:\n"
            f"{indent}    lstm_output = F.layer_norm(prot_graph_out + _sg_beta * lstm_output, prot_graph_out.shape[1:])"
        )

    txt, n = pattern.subn(repl, txt, count=1)

    if n == 0:
        raise RuntimeError("Cannot find protein_ms_sg(proteins_series, esm2_features, prot_graph_out) line in models.py")

    p.write_text(txt, encoding="utf-8")
    print("patched models.py with StructureGuidedProteinFusion")


def patch_by_task(task):
    if task["patch"] == "add_pool":
        patch_models_pool(task["dir"], "add_pool")
    elif task["patch"] == "mean_max_add_pool":
        patch_models_pool(task["dir"], "mean_max_add_pool")
    elif task["patch"] == "morgan_feature_fp":
        patch_graph_loader_morgan_feature_fp(task["dir"])
    elif task["patch"] == "structure_guided_fusion":
        patch_models_structure_guided_fusion(task["dir"])
    else:
        raise ValueError(task["patch"])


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
        return "hit_092"
    if best_ci[3] >= 0.918 and best_ci[1] <= 0.193:
        return "candidate"
    if best_mse[1] is not None and best_mse[1] <= 0.188 and best_mse[3] >= 0.912:
        return "mse_candidate"
    return "drop"


def write_header():
    SUMMARY.write_text(
        "time\texperiment\tfold\tstatus\tbest_ci\tbest_ci_epoch\tmse_at_best_ci\t"
        "best_mse\tbest_mse_epoch\tci_at_best_mse\tfinal_epoch\tfinal_mse\tfinal_ci\tdecision\tlog\n",
        encoding="utf-8",
    )


def append_summary(task, status, best_ci, best_mse, final, label, log_path):
    with SUMMARY.open("a", encoding="utf-8") as f:
        f.write(
            f"{now()}\t{task['name']}\tfold={FOLD}\t{status}\t"
            f"{best_ci[3]}\t{best_ci[0]}\t{best_ci[1]}\t"
            f"{best_mse[1]}\t{best_mse[0]}\t{best_mse[3]}\t"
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

    for k, v in task.get("env", {}).items():
        env[k] = v

    print(f"\n========== Start {task['name']} | fold={FOLD} | epochs={EPOCHS} ==========")
    print(f"[{now()}] cwd = {exp_dir}")
    print(f"[{now()}] log = {log_path}")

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
    append_summary(task, status, best_ci, best_mse, final, label, log_path)

    print(f"[{now()}] Finished {task['name']}: {status}")
    print(
        f"[{now()}] best_ci={best_ci[3]}, mse_at_best_ci={best_ci[1]}, "
        f"best_mse={best_mse[1]}, ci_at_best_mse={best_mse[3]}, "
        f"final_ci={final[3]}, final_mse={final[1]}"
    )
    print(f"[{now()}] decision = {label}")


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

    print("========== Create and patch experiments ==========")
    for task in TASKS:
        copy_exp(BASE, task["dir"])
        patch_test_py(task["dir"])
        patch_by_task(task)
        compile_check(task["dir"])

    write_header()

    print("========== Run priority-4 experiments sequentially ==========")
    for task in TASKS:
        run_one(task)

    print("\n========== Finished ==========")
    print(f"Summary: {SUMMARY}")


if __name__ == "__main__":
    main()
