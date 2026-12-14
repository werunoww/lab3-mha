"""Диспетчер файловых контрактов. Запускается из корня проекта."""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from audit import audit


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_tests():
    data = load("tests/manifest.json")
    check(data == {"operators": ["layernorm", "mha"],
                   "files": ["tests/test_layernorm.py", "tests/test_mha.py"],
                   "imports": ["pytest", "torch", "triton"]}, "Неверный manifest.json")
    for path in data["files"]:
        tree = ast.parse(Path(path).read_text())
        names = [f.name for f in tree.body if isinstance(f, ast.FunctionDef)]
        check(sum(n.startswith("test_") for n in names) >= 3, path)


def validate_env():
    check(load("contracts/env.json") == ENV, "Нет подтверждения среды")
    check(all(Path(f).is_file() for f in ENV["files"]), "Пропущен файл среды")
    pins = Path("requirements.txt").read_text().splitlines()
    check(all(re.fullmatch(r"[a-zA-Z0-9_-]+==[0-9]+(?:[.][0-9]+)+", p) for p in pins),
          "Требуются точные версии без параметров pip")
    check({p.split("==")[0] for p in pins} ==
          {"torch", "triton", "pytest", "pytest-cov", "numpy", "coverage"}, "Неверный список зависимостей")


def validate_run():
    run = load("contracts/run.json")
    check(run["exit_code"] == 0 and run["status"] == "OK" and
          all(r["exit_code"] == 0 for r in run["commands"]), "Ошибка установки или pytest")
    check(Path("coverage.xml").exists() and Path("logs/last_run.log").exists(), "Нет XML или лога")


def validate_result():
    expected = audit("coverage.xml", threshold)
    actual = load(RESULT)
    check(actual.keys() == expected.keys(), "Неверные ключи вердикта")
    for k in expected:
        if k != "recommendation":
            check(actual[k] == expected[k], "Несовпадение с XML: " + k)
    check(isinstance(actual["recommendation"], str) and
          (actual["status"] == "PASS" or actual["recommendation"].strip()), "Нет рекомендации")


def agent(role, prompt):
    # Явная цепочка важна для пользовательских ролей с mode=all.
    models = load(".omo/omo.jsonc")["agents"][role]["models"]
    last = None
    for model in models:
        if mode == "tui":
            cmd = ["opencode", "--agent", role, "--model", model, "--prompt", prompt]
            print("$", *cmd)
            rc = subprocess.call(cmd)
            check(rc == 0, f"OpenCode TUI: exit_code={rc}")
            return
        cmd = ["opencode", "run", "--agent", role, "--model", model, "--format", "json", prompt]
        print("$", *cmd)
        p = subprocess.Popen(cmd, start_new_session=True)
        try:
            rc = p.wait(timeout=int(os.environ.get("AGENT_TIMEOUT", "600")))
            last = f"exit_code={rc}"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            rc, last = 124, "timeout"
        print(role, model, last)
        # Никогда не повторяем уже начатую установку или тесты при ошибке.
        if role in ("sisyphus", "test-runner") and (Path("contracts/run.json").exists() or Path("logs/runner.log").exists()):
            check(rc == 0, f"{role}: {last}")
            return
        artifact = {"sisyphus": RESULT, "test-designer": "tests/manifest.json",
                    "env-engineer": "contracts/env.json", "test-runner": "contracts/run.json",
                    "coverage-auditor": RESULT}[role]
        if Path(artifact).exists():
            check(rc == 0, f"{role}: {last}")
            return
        print("Нет нового контракта", artifact)
    raise RuntimeError(f"{role}: цепочка исчерпана, {last}")


def iteration(i):
    global stage
    for f in (RESULT, "coverage.xml", "contracts/run.json", "contracts/env.json",
              "logs/last_run.log", "logs/runner.log"):
        Path(f).unlink(missing_ok=True)
    save("contracts/job.json", dict(mode=mode, iteration=i, max_iterations=limit,
                                    threshold=threshold, mha={"config":"A","batch":8,"seq_len":128,"heads":8,"head_dim":64},
                                    operators=["layernorm", "mha"]))
    if online:
        Path("tests/manifest.json").unlink(missing_ok=True)
    print(f"mode={mode}, iteration={i}/{limit}, threshold={threshold}")
    if mode in ("ulw", "tui"):
        stage = "sisyphus"
        agent(stage, 'ulw {"workflow":"contracts/orchestration.md","job":"contracts/job.json"}')
    for role, validator in STEPS:
        stage = role
        print("==", role, "==" if online else "== локальная проверка без LLM")
        if mode == "script":
            agent(role, '{"job":"contracts/job.json","format":"contracts/formats.md"}')
        elif not online:
            if role == "env-engineer":
                save("contracts/env.json", ENV)
            elif role == "test-runner":
                subprocess.run([sys.executable, "tools/runner.py"], check=True)
            elif role == "coverage-auditor":
                save(RESULT, audit("coverage.xml", threshold))
        validator()
    result = load(RESULT)
    print(json.dumps(result, ensure_ascii=False))
    return result


def snapshot(i):
    dest = Path("logs") / mode / f"iteration-{i}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in [RESULT, "coverage.xml", "tests/manifest.json", "logs/last_run.log",
              "logs/runner.log", "requirements.txt", "Dockerfile", *Path("contracts").glob("*.json"),
              *Path("tests").glob("test_*.py")]:
        if Path(f).is_file():
            shutil.copyfile(f, dest / Path(f).name)


ENV = {"status": "OK", "files": ["requirements.txt", "Dockerfile", "ENV.md"]}
RESULT = "pipeline_result.json"
STEPS = [("test-designer", validate_tests), ("env-engineer", validate_env),
         ("test-runner", validate_run), ("coverage-auditor", validate_result)]
mode = sys.argv[1]
online = mode in ("script", "ulw", "tui")
check(online or mode in ("local", "repair-demo"), "Используйте script, ulw, tui, local или repair-demo")
limit = int(os.getenv("MAX_ITERATIONS", "3"))
threshold = float(os.getenv("THRESHOLD", "80"))
check(1 <= limit <= 20 and 0 <= threshold <= 100, "Некорректный лимит или порог")
Path("contracts/feedback.json").unlink(missing_ok=True)
backup = Path("tests/manifest.json")
original = backup.read_bytes() if backup.exists() else None
for i in range(1, limit + 1):
    stage = "init"
    try:
        result = iteration(i)
    except Exception as exc:
        error = dict(status="ERROR", stage=stage, mode=mode, reason=str(exc), coverage=None)
        if Path(RESULT).exists():
            shutil.copyfile(RESULT, "logs/rejected_result.json")
        save(RESULT, error)
        print(json.dumps(error, ensure_ascii=False))
        snapshot(i)
        if original is not None and not backup.exists():
            backup.write_bytes(original)
        sys.exit(2)
    snapshot(i)
    if result["status"] == "PASS":
        sys.exit(0)
    save("contracts/feedback.json", result)
    if mode == "local" or (mode == "repair-demo" and i >= 2):
        break
print("Порог не достигнут. См. contracts/feedback.json")
sys.exit(1)
