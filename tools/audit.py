"""Эталонная проверка контракта аудитора и локальный анализ XML."""
import xml.etree.ElementTree as ET
from decimal import Decimal


def audit(filename, threshold):
    root = ET.parse(filename).getroot()
    rate = Decimal(root.attrib["line-rate"]) * 100
    if root.tag != "coverage" or not 0 <= rate <= 100 or int(root.attrib["lines-valid"]) <= 0:
        raise ValueError("Некорректный отчёт покрытия")
    lines, branches = [], []
    for cls in root.findall(".//class"):
        name = cls.attrib["filename"]
        missed = []
        for line in cls.findall("./lines/line"):
            n = line.attrib["number"]
            if int(line.attrib["hits"]) == 0:
                missed.append(n)
            for dst in line.get("missing-branches", "").split(","):
                if dst.strip():
                    branches.append(f"{name}:{n}->{dst.strip()}")
        if missed:
            lines.append(name + ":" + ",".join(missed))
    passed = rate >= Decimal(str(threshold))
    hint = ""
    if not passed:
        hint = "Добавить проверки для " + ", ".join(sorted({x.split(":")[0] for x in lines + branches}))
        if any("mha.py" in x for x in lines):
            hint += ". Запустить MHA с B=1 и S=65, затем конфигурацию A (batch=8, seq_len=128)"
        hint += ". Для строк JIT проверить выполнение с TRITON_INTERPRET=1."
    return dict(status="PASS" if passed else "FAIL", coverage=float(rate), threshold=threshold,
                uncovered=lines, missing_branches=branches, recommendation=hint)


def reconcile(raw, filename, threshold):
    """Проверить решение аудитора и привести два перечня к порядку XML."""
    expected = audit(filename, threshold)
    if not isinstance(raw, dict) or raw.keys() != expected.keys():
        raise ValueError("Неверные поля вердикта, см. contracts/formats.md")
    for key in ("status", "coverage", "threshold"):
        if isinstance(raw[key], bool) or raw[key] != expected[key]:
            raise ValueError(f"Пересчитай {key} по coverage.xml и contracts/job.json")
    note = raw["recommendation"]
    if not isinstance(note, str) or (raw["status"] == "FAIL" and not note.strip()):
        raise ValueError("При FAIL нужна непустая рекомендация")
    if raw["status"] == "PASS" and note != "":
        raise ValueError("При PASS нужна пустая рекомендация")
    result = raw.copy()
    for key in ("uncovered", "missing_branches"):
        if not isinstance(raw[key], list) or not all(isinstance(s, str) for s in raw[key]):
            raise ValueError(f"{key} должен быть массивом строк")
        result[key] = expected[key]
    return result
