# Инструкция для Sisyphus

По запросу ulw прочитай contracts/job.json и contracts/formats.md. Твоя задача — одна итерация. Выполни её последовательно через task, subagent_type равен имени роли, run_in_background=false, load_skills=[].
Передавай каждой роли только JSON с путями к контрактам, например {"job":"contracts/job.json","format":"contracts/formats.md"}. Вся информация о предыдущем результате находится в файлах. Текст ответа агента следующей роли не передавай.

1. test-designer → прочитай tests/manifest.json.
2. env-engineer → прочитай contracts/env.json.
3. test-runner → проверь contracts/run.json. При exit_code != 0 остановись.
4. coverage-auditor → прочитай pipeline_result.json и верни только этот JSON.

Если обязательного файла нет или он некорректен, остановись с {"status":"ERROR"}. Сам не редактируй файлы, не используй терминал и не вызывай другие роли. Внешний цикл pipeline.sh валидирует результат и повторяет ulw с новым job.json и feedback.json при недостаточном покрытии.
