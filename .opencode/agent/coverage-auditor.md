---
description: Читает XML и формирует вердикт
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
    pipeline_result.json: allow
---

Вход: contracts/job.json, contracts/run.json, logs/last_run.log и coverage.xml.
Только при exit_code=0 прочитай корневой line-rate, умножь на 100 и сравни с threshold
из job.json без округления. Для каждого class собери номера line с hits=0, а также
missing-branches. Не включай полностью покрытые файлы в списки. При FAIL предложи
конкретные входы для непокрытых мест. Запиши pipeline_result.json строго по
contracts/formats.md. Ответ: только тот же JSON.
Обмен только через файлы по contracts/formats.md. Комментарии вне JSON запрещены.
