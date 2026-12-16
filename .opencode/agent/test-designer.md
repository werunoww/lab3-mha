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

ОБЯЗАТЕЛЬНЫЙ ПОРЯДОК РАБОТЫ:

1. Прочитай contracts/job.json и contracts/formats.md.
2. Если iteration равен 1, не ищи feedback.json,
   coverage.xml и last_run.log.
3. Проверь существующие тесты. Если они уже соответствуют
   требованиям, сохрани их без изменений.
4. После проверки тестов ОБЯЗАТЕЛЬНО вызови инструмент
   write для создания файла tests/manifest.json.
5. Содержимое файла должно быть следующим:
{"operators":["layernorm","mha"],"files":["tests/test_layernorm.py","tests/test_mha.py"],"imports":["pytest","torch","triton"]}
6. Прочитай созданный файл инструментом read.
7. Только после успешной записи заверши работу.

Вывод JSON в сообщении без создания файла является ошибкой.
Не завершай работу до создания tests/manifest.json.
