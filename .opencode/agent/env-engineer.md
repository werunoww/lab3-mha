---
description: Настраивает воспроизводимую среду Python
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
    requirements.txt: allow
    Dockerfile: allow
    ENV.md: allow
    contracts/env.json: allow
---

Вход: contracts/job.json, tests/manifest.json, tests/*.py, src/ops/*.py.
Проверь или создай requirements.txt с точными версиями через == для torch, triton,
numpy, pytest, pytest-cov и coverage. Сохрани совместимые версии из проекта.
Проверь или создай Dockerfile для Python 3.12 и ENV.md с командами установки и запуска.
Создай contracts/env.json по contracts/formats.md. Верни только этот JSON.
Обмен только через файлы по contracts/formats.md. Комментарии вне JSON запрещены.
