# Среда ЛР3: LayerNorm и MHA (PyTorch + Triton)

Требуется Python 3.12. Точные версии зависимостей зафиксированы в `requirements.txt`.

## Установка

```bash
python -m pip install -r requirements.txt
```

## Запуск тестов

```bash
python -m pytest tests -vs --cov=src --cov-branch --cov-report=xml --cov-report=term-missing
```

Та же команда входит в скрипт конвейера (установка + pytest + XML):

```bash
python tools/runner.py
```

## Docker

```bash
docker build -t lab3 .
docker run --rm lab3
```

## Переменные окружения

- `TRITON_INTERPRET=1` — интерпретатор Triton на CPU; задаётся в `tests/conftest.py`, если CUDA недоступна, и предустановлена в Dockerfile.
- `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` — ограничения потоков, задаются в `pipeline.sh`.
