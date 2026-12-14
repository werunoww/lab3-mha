"""Команда исполнителя. Любая ошибка останавливает прогон до аудита."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
Path("logs").mkdir(exist_ok=True)
Path("contracts").mkdir(exist_ok=True)
for old in ("coverage.xml", "contracts/run.json", "pipeline_result.json"):
    Path(old).unlink(missing_ok=True)
job = json.loads(Path("contracts/job.json").read_text())
target = "tests/test_layernorm.py" if job["mode"] == "repair-demo" and job["iteration"] == 1 else "tests"
commands = []
if os.getenv("LAB_PREINSTALLED") != "1":
    commands.append(["-m", "pip", "install", "-r", "requirements.txt"])
commands.append(["-m", "pytest", target, "-vs", "--cov=src", "--cov-branch",
                 "--cov-report=xml", "--cov-report=term-missing"])
results = []
path = Path("logs/runner.log")
with path.open("w") as log:
    for args in commands:
        cmd = "python " + " ".join(args)
        print("$", cmd, file=log, flush=True)
        rc = subprocess.call([sys.executable, *args], stdout=log, stderr=subprocess.STDOUT)
        results.append({"command": cmd, "exit_code": rc})
        print("exit_code =", rc, file=log, flush=True)
        if rc:
            break
    if not rc and not Path("coverage.xml").is_file():
        rc = 3
        print("Missing coverage.xml", file=log)
tail = "".join(path.read_text(errors="replace").splitlines(True)[-50:])
Path("logs/last_run.log").write_text(tail)
report = dict(status="OK" if not rc else "ERROR", exit_code=rc, commands=results,
              log="logs/last_run.log", xml="coverage.xml" if not rc else None)
Path("contracts/run.json").write_text(json.dumps(report, indent=2))
print(tail)
sys.exit(rc)
