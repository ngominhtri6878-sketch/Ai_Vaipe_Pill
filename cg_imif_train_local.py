import argparse
import os
import platform
import subprocess
import sys

# Windows + spawn: nhieu worker DataLoader thuong cham hon hoac treo lau o get_loaders; mac dinh 0 giong ban cu.
_MAC_DINH_NUM_WORKERS = 0 if platform.system() == "Windows" else 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_tasks", type=int, default=3)
    parser.add_argument("--approach", default="lucir_multistream_histo")
    parser.add_argument("--network", default="resnet50")
    parser.add_argument("--nepochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_path", default=r"d:\files\results\cg_imif")
    parser.add_argument("--python_exe", default=None)
    parser.add_argument("--num_exemplars_per_class", type=int, default=4)
    parser.add_argument("--lucir_k", type=int, default=1)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=_MAC_DINH_NUM_WORKERS,
        help=f"DataLoader workers (mac dinh {_MAC_DINH_NUM_WORKERS} tren may nay). Windows: thuong de 0; Linux: thu 4-8.",
    )
    args = parser.parse_args()

    cg_src = r"d:\files\third_party\cg_imif\src"
    data_root = r"d:\files\data\cg_imif"
    os.makedirs(args.results_path, exist_ok=True)

    env = os.environ.copy()
    env["CG_IMIF_DATA_ROOT"] = data_root
    # Tránh buffer stdout khi disk_logger bọc sys.stdout — epoch | Epoch ...| mới lên màn hình kịp thời.
    env["PYTHONUNBUFFERED"] = "1"

    # ai_env (Python 3.14) co the bi torch hong -> ModuleNotFoundError: torch.sparse
    # Uu tien ai_env_cuda311 (Python 3.11 + torch cu121) neu co.
    candidate_python = args.python_exe
    if not candidate_python:
        cuda311 = r"d:\files\ai_env_cuda311\Scripts\python.exe"
        legacy = r"d:\files\ai_env\Scripts\python.exe"
        if os.path.exists(cuda311):
            candidate_python = cuda311
        elif os.path.exists(legacy):
            candidate_python = legacy
        else:
            candidate_python = sys.executable

    cmd = [
        candidate_python,
        "main_incremental_intermediate_fusion.py",
        "--approach",
        args.approach,
        "--datasets",
        "pill_local_x_multistream_true_norm",
        "--network",
        args.network,
        "--num-tasks",
        str(args.num_tasks),
        "--nepochs",
        str(args.nepochs),
        "--batch-size",
        str(args.batch_size),
        "--results-path",
        args.results_path,
        "--seed",
        str(args.seed),
        "--num-workers",
        str(args.num_workers),
        "--gpu",
        str(args.gpu),
        "--num-exemplars-per-class",
        str(args.num_exemplars_per_class),
    ]
    if "lucir" in args.approach:
        cmd.extend(["--K", str(args.lucir_k)])

    print("Running:", " ".join(cmd))
    print(
        "Sau log 'WARNING: ... already exists' (nếu có), bước get_loaders có thể im lặng vài phút; "
        "rồi sẽ thấy taskcla / Task 0 / dòng '| Epoch ...|'."
    )
    subprocess.run(cmd, cwd=cg_src, env=env, check=True)


if __name__ == "__main__":
    main()
