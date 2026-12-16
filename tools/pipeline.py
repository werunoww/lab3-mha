"""Диспетчер файловых контрактов. Запускается из корня проекта."""
import ast
import json
import os
from pathlib import Path
from xml.etree.ElementTree import ParseError
import re
import shutil
import signal
import subprocess
import sys
from audit import audit, reconcile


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
    raw = load(RESULT)
    result = reconcile(raw, "coverage.xml", threshold)
    fields = [k for k in result if raw[k] != result[k]]
    if fields:
        # Сохраняем исходный ответ до исправления перечней.
        shutil.copyfile(RESULT, "logs/auditor_raw.json")
        save(RESULT, result)
        print("Списки восстановлены по XML:", ", ".join(fields))
    print("Контракт проверен:", result["status"], result["coverage"], "%",
          "| строк без покрытия:", sum(len(x.rsplit(":", 1)[1].split(","))
                                      for x in result["uncovered"]),
          "| переходов:", len(result["missing_branches"]))


def check_or_retry():
    try:
        validate_result()
    except (ValueError, FileNotFoundError) as error:
        if not online:
            raise
        if Path(RESULT).exists():
            shutil.copyfile(RESULT, "logs/auditor_rejected.json")
            Path(RESULT).unlink()
        save("contracts/audit_feedback.json", {"error": str(error)})
        print("Повторная проверка аудитором:", error)
        agent("coverage-auditor", json.dumps({
            "job": "contracts/job.json", "format": "contracts/formats.md",
            "correction": "contracts/audit_feedback.json"}))
        validate_result()


def agent(role, prompt, retry=True):
    # Явная цепочка важна для пользовательских ролей с mode=all.
    models = load(".omo/omo.jsonc")["agents"][role]["models"]
    local_llm = os.getenv("LAB_OLLAMA") == "1"
    if local_llm and mode == "script" and retry:
        tasks = {
            "env-engineer": "Прочитай tests/manifest.json, requirements.txt, Dockerfile и ENV.md. Проверь зависимости. Если всё готово, вызови write для contracts/env.json по пункту 3 contracts/formats.md.",
            "test-runner": "Вызови bash ровно один раз для команды python tools/runner.py. Затем прочитай contracts/run.json."
        }
        if role in tasks:
            prompt = json.dumps(dict(json.loads(prompt), task=tasks[role]), ensure_ascii=False)

    if local_llm:
        models = ["ollama/lab3-qwen:4b"]
    last = None
    for model in models:
        env = os.environ.copy()
        if local_llm:
            cfg = json.loads(env.get("OPENCODE_CONFIG_CONTENT") or "{}")
            cfg.update(enabled_providers=["ollama"], model=model, small_model=model)
            for name, _ in STEPS:
                cfg.setdefault("agent", {}).setdefault(name, {})["model"] = model
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg)
        if mode == "tui" and role == "sisyphus":
            cmd = ["opencode", "--agent", role, "--model", model, "--prompt", prompt]
            print("$", *cmd)
            rc = subprocess.call(cmd, env=env)
            check(rc == 0, f"OpenCode TUI: exit_code={rc}")
            return
        cmd = ["opencode", "run", "--agent", role, "--model", model, "--format", "json", prompt]
        if local_llm and role != "sisyphus":
            cmd.insert(2, "--pure")
        print("$", *cmd)
        p = subprocess.Popen(cmd, start_new_session=True, env=env)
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
        if role == "coverage-auditor" and rc == 0 and model == models[-1]:
            return  # check_or_retry проверит отсутствие файла.
        print("Нет нового контракта", artifact)
        if retry and local_llm and mode == "script" and rc == 0 and role == "env-engineer":
            print("env-retry: повторная проверка среды")
            data = json.loads(prompt)
            data["task"] = "Проверь файлы среды. При готовности обязательно запиши contracts/env.json инструментом write и прочитай его через read."
            data["output"] = "contracts/env.json"
            return agent(role, json.dumps(data, ensure_ascii=False), retry=False)

        if retry and local_llm and mode == "script" and rc == 0 and role == "test-designer":
            print("Повторный вызов test-designer для записи манифеста")
            return agent(role, json.dumps({
                "job": "contracts/job.json",
                "format": "contracts/formats.md",
                "task": "Проверь оба тестовых модуля. Если они готовы, вызови write и создай tests/manifest.json по пункту 2 contracts/formats.md. Проверь файл через read.",
                "output": "tests/manifest.json"
            }, ensure_ascii=False), retry=False)
    raise RuntimeError(f"{role}: цепочка исчерпана, {last}")


def iteration(i):
    global stage
    for f in (RESULT, "contracts/audit_feedback.json", "logs/auditor_raw.json",
              "logs/auditor_rejected.json", "coverage.xml", "contracts/run.json", "contracts/env.json",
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
    for f in [RESULT, "logs/auditor_raw.json", "logs/auditor_rejected.json",
              "coverage.xml", "tests/manifest.json", "logs/last_run.log",
              "logs/runner.log", "requirements.txt", "Dockerfile", *Path("contracts").glob("*.json"),
              *Path("tests").glob("test_*.py")]:
        if Path(f).is_file():
            shutil.copyfile(f, dest / Path(f).name)


ENV = {"status": "OK", "files": ["requirements.txt", "Dockerfile", "ENV.md"]}
RESULT = "pipeline_result.json"
STEPS = [("test-designer", validate_tests), ("env-engineer", validate_env),
         ("test-runner", validate_run), ("coverage-auditor", check_or_retry)]
mode = sys.argv[1]
online = mode in ("script", "ulw", "tui", "audit")
if mode in ("review", "audit"):
    # Разбор уже выполненного запуска. Не удалять XML и логи тестирования.
    try:
        threshold = load("contracts/job.json")["threshold"]
        check(type(threshold) in (float, int) and 0 <= threshold <= 100, "Неверный порог")
        validate_run()
        if mode == "audit":
            Path("contracts/feedback.json").unlink(missing_ok=True)
            if Path(RESULT).exists():
                shutil.copyfile(RESULT, "logs/before_audit.json")
                Path(RESULT).unlink()
            Path("contracts/audit_feedback.json").unlink(missing_ok=True)
            agent("coverage-auditor", '{"job":"contracts/job.json","format":"contracts/formats.md"}')
        check_or_retry()
        reviewed = load(RESULT)
        if reviewed["status"] == "FAIL":
            save("contracts/feedback.json", reviewed)
        else:
            Path("contracts/feedback.json").unlink(missing_ok=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ParseError) as error:
        print("ERROR:", error)
        sys.exit(2)
    sys.exit(0)  # подтверждён корректный отчёт, сам вердикт может быть FAIL
check(online or mode in ("local", "repair-demo"), "Используйте script, ulw, tui, local, repair-demo, review или audit")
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
