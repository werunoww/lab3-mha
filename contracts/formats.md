# Файловые контракты

Все пути отсчитываются от корня проекта. Кодировка UTF-8. Ответы агентов не передаются следующему агенту сообщениями. Между этапами используются только файлы. JSON без Markdown, лишних полей и комментариев.

1. Вход — contracts/job.json. Поля mode, threshold (0–100), max_iterations, iteration, operators, mha. Для MHA задана только конфигурация A (batch=8, seq_len=128, heads=8, head_dim=64) и отдельные граничные проверки.
2. test-designer записывает tests/test_layernorm.py, tests/test_mha.py и tests/manifest.json
`{"operators":["layernorm","mha"],"files":["tests/test_layernorm.py","tests/test_mha.py"],"imports":["pytest","torch","triton"]}`
3. env-engineer записывает requirements.txt, Dockerfile, ENV.md и contracts/env.json
`{"status":"OK","files":["requirements.txt","Dockerfile","ENV.md"]}`
4. test-runner одной командой создаёт contracts/run.json с полями status, exit_code, commands, log, xml. Обязателен exit_code=0. В этом случае есть coverage.xml. Полный вывод в logs/runner.log, последние 50 строк в logs/last_run.log.
5. coverage-auditor создаёт pipeline_result.json. Пример структуры при неполном покрытии
`{"status":"FAIL","coverage":72.5,"threshold":80,"uncovered":["ops/mha.py:12,15"],"missing_branches":["ops/mha.py:11->12"],"recommendation":"Проверить неполный блок"}`
Используй filename из XML без добавления src/. Для каждого файла одна строка со всеми пропусками через запятую в порядке XML. Каждая пропущенная ветвь — отдельная строка. При отсутствии пропусков используй пустые массивы. Рекомендация при PASS — пустая строка. При FAIL вердикт передаётся по contracts/feedback.json. ERROR формируется внешней обвязкой, когда конвейер оборван.

## Сверка с XML

После успешного запуска тестов аудитор отвечает за процент, порог, вердикт и рекомендацию.
Диспетчер сверяет их формат, процент, порог и вердикт. Оба перечня формируются
из XML в порядке документа. Если агент пропустил строки или объединил переходы,
его исходный JSON сохраняется в logs/auditor_raw.json. Сверка списков не меняет
вердикт и текст модели. Корректность смысла рекомендации проверяется отдельно.

Если решение отсутствует или некорректно, диспетчер передаёт ошибку аудитору
один раз через contracts/audit_feedback.json с полем error. Повторный сбой
останавливает конвейер. contracts/feedback.json предназначен для test-designer
только после проверки FAIL.

Из корня проекта после успешного pytest можно выполнить:
- python tools/pipeline.py review — проверить существующий ответ без обращений к моделям.
- LAB_OLLAMA=1 python tools/pipeline.py audit — заново вызвать только аудитора локально.
- LAB_OLLAMA=1 bash pipeline.sh script — скриптовый запуск ролей через локальный OpenCode.

Для двух режимов отдельного аудита код 0 означает корректный отчёт, код 2 — ошибку.
Режимы требуют contracts/job.json, contracts/run.json, logs/last_run.log и coverage.xml.
Для Ollama нужна модель lab3-qwen:4b на 127.0.0.1:11434 с контекстом 65536.
