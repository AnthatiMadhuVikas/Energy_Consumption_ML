"""One command for the whole pipeline: download -> EDA -> train -> report.
   python run_all.py            full run (real data, full grids)
   python run_all.py --fast     quick run with reduced grids (for checking)"""
import subprocess, sys
import common as C
import data

fast = ["--fast"] if "--fast" in sys.argv else []
path = data.download()
for cmd in (["eda.py", "--data", str(path)], ["train.py", "--data", str(path)] + fast, ["make_report.py"]):
    print("\n>>>", " ".join(cmd)); subprocess.run([sys.executable, *cmd], check=True)
print("\nDone. Now run:  streamlit run app.py")
