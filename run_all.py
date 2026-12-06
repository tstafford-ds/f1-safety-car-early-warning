'''Single entry point: runs every notebook of the project in order (00 -> 06).

Usage (from the project folder, any OS):
    python run_all.py                 ##run everything
    python run_all.py --start 03      ##start at 03 (00-02 already done)

In Google Colab (GPU runtime, recommended for 03):
    from google.colab import drive; drive.mount("/content/drive")
    %cd /content/drive/MyDrive/F1_SC_Project
    !python run_all.py
'''
import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

##Settings
ROOT = Path(__file__).resolve().parent  ##Project folder = folder of this script, no hardcoded path
NOTEBOOKS = [
    "00_history", "00b_season_2026", "00c_sprints", "01_data_cleaning", "02_feature_engineering",
    "03_model", "04_incident_escalation", "05_live_dashboard", "06_results",
]

##Hidden first cell: work in the project folder; in Colab, Drive is already mounted by the caller
SETUP = f'''import os
os.chdir(r"{ROOT}")
try:
    from google.colab import drive
    drive.mount = lambda *a, **k: print("Drive already mounted (run_all.py)")
except ImportError:
    pass'''


def run_notebook(name):
    '''Run one notebook top to bottom and save it with its outputs.'''
    path = ROOT / f"{name}.ipynb"
    nb = nbformat.read(path, as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(SETUP))  ##Added for the run only, removed before saving
    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        nb.cells.pop(0)
        nbformat.write(nb, path)  ##Save outputs (also the partial run if a cell failed)


def main():
    '''Run the notebooks in order and stop at the first error.'''
    parser = argparse.ArgumentParser(description="Run the F1 safety car project end to end")
    parser.add_argument("--start", default="00", help="first notebook to run, e.g. 03 or 00b")
    args = parser.parse_args()

    todo = NOTEBOOKS[[n.split("_")[0] for n in NOTEBOOKS].index(args.start):]
    missing = [n for n in todo if not (ROOT / f"{n}.ipynb").exists()]
    if missing:
        sys.exit(f"Notebooks not found in {ROOT}: {missing}")
    if not any((ROOT / "data" / "raw" / "mendeley").glob("*")):
        sys.exit("Put the Mendeley dataset in data/raw/mendeley/ first (see README.md)")

    for name in todo:
        t0 = time.time()
        print(f"running {name} ...", flush=True)
        try:
            run_notebook(name)
        except CellExecutionError as e:
            print(f"\nFAILED in {name}: the notebook was saved with the error, open it to see the cell\n{e}")
            sys.exit(1)
        print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\nAll notebooks ran. Figures and tables: reports/figures, reports/tables")


if __name__ == "__main__":
    main()
