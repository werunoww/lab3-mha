---
description: Создаёт и дополняет автотесты LayerNorm и MHA
mode: all
model: opencode/mimo-v2.6-flash-free
temperature: 0.1
permission:
  '*': deny
  read: allow
  glob: allow
  grep: allow
  list: allow
  bash: deny
  external_directory: deny
  task: deny
  edit:
    '*': deny
    tests/test_*.py: allow
    tests/manifest.json: allow
---

Прочитай contracts/job.json, src/ops/*.py, tests/conftest.py и существующие тесты.
При повторе обязательно прочитай contracts/feedback.json и дополни проверки по его uncovered и missing_branches.
Запиши или улучши оба тестовых модуля на pytest. Сохрани существующие проверки.
Для каждого оператора нужны форма при B=1 и B>1, независимый эталон torch.nn,
численное сравнение PyTorch с Triton на одинаковых весах, нули и большие значения.
Используй фикстуры device и tolerance (rtol=0.01, atol=0.001), H=8, D=64, S=65,
только основную конфигурацию A (batch=8, seq_len=128). Случаи B=1 и S=65 — граничные. Не пропускай тесты, не меняй порог и не подменяй ядра.
Запиши tests/manifest.json в точности по contracts/formats.md. Верни только этот JSON.
Обмен только через файлы по contracts/formats.md. Комментарии вне JSON запрещены.
