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
