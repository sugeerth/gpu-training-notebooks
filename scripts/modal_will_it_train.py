"""Run the Will it train? measurement on a Modal GPU and get the link back locally.

    pip install modal && modal setup
    modal run scripts/modal_will_it_train.py                  # T4
    modal run scripts/modal_will_it_train.py --gpu A100-40GB  # or L4, A10G, H100, H200, B200 ...
    modal run scripts/modal_will_it_train.py --gpu H100 --quick

The measurement script is uploaded as-is (it is generated from Will_It_Train_Measured.ipynb).
Results land in ./will_it_train_modal/ with the figures, and the page link is printed.
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4", "transformers>=4.57", "peft>=0.17", "bitsandbytes>=0.46", "accelerate",
                 "matplotlib", "ipython", "liger-kernel")
    .add_local_file(HERE / "will_it_train_measure.py", "/root/will_it_train_measure.py")
)
app = modal.App("will-it-train", image=image)


@app.function(timeout=2 * 3600)
def measure(args: list[str]) -> dict[str, bytes]:
    import subprocess

    out = Path("/root/out")
    out.mkdir(exist_ok=True)
    subprocess.run(["python", "/root/will_it_train_measure.py", "--platform", "Modal", *args], cwd=out, check=True)
    return {p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".json", ".png")}


@app.local_entrypoint()
def main(gpu: str = "T4", quick: bool = False, no_rl: bool = False):
    args = (["--quick"] if quick else []) + (["--no-rl"] if no_rl else [])
    files = measure.with_options(gpu=gpu).remote(args)
    dest = Path("will_it_train_modal")
    dest.mkdir(exist_ok=True)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    print(f"saved {len(files)} files to {dest}/ (the link is in the log above)")
