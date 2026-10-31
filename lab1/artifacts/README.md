# Результаты ЛР1

Получены **31 октября 2026 года** выполнением [task.ipynb](../task.ipynb) сверху вниз. Все 10 кодовых ячеек завершились без ошибок. Шесть тестов из [test_experiment.py](../test_experiment.py) прошли. Seed — 42, обучение на CPU; версии — [requirements.txt](../requirements.txt).

## Табличные задачи

| Метрика test | Нейросеть | Базовый прогноз train |
| --- | ---: | ---: |
| Регрессия: MAE, USD | 977,62 | 4 578,09 |
| Регрессия: RMSE, USD | 1 771,62 | 6 359,77 |
| Регрессия: R² | 0,9224 | −0,0002 |
| Классификация: accuracy | 0,7627 | 0,4994 |
| Классификация: macro-F1 | 0,6968 | — |
| Классификация: weighted-F1 | 0,7558 | — |

Для регрессии baseline — средняя цена train; для классификации — наиболее частый класс train. Test не используется для выбора эпохи. Из 38 531 строк автомобилей после удаления точных дубликатов осталось 38 491: train/validation/test = 24 633/6 159/7 699. Для студентов — 2 831/708/885.

| Класс | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Dropout | 0,8153 | 0,7148 | 0,7617 |
| Enrolled | 0,5185 | 0,4403 | 0,4762 |
| Graduate | 0,8024 | 0,9095 | 0,8526 |

Класс Enrolled различается хуже остальных. Оценки относятся к одному фиксированному разделению; классификатор использует в том числе результаты двух семестров. Датасеты выбраны по указанию пользователя; таблица по ссылке устарела (уточнение пользователя).

Точные числа и истории обучения: [regression_metrics.json](regression_metrics.json), [classification_metrics.json](classification_metrics.json).

Графики: [регрессия — loss](regression_loss.png), [регрессия — предсказания](regression_predictions.png), [классификация — loss](classification_loss.png), [матрица ошибок](classification_confusion.png).

## Word2Vec

Корпус: 4 000 новостей AG News, train/validation = 3 200/800. Словарь — 2 000 известных слов плюс PAD/UNK, окно ±2, размерность — 48. Словарь построен только по train.

| Модель | Train-примеров | Validation-примеров | Эпох выполнено | Лучшая validation-loss |
| --- | ---: | ---: | ---: | ---: |
| CBOW | 90 652 | 22 020 | 9 | 5,6435 |
| SkipGram | 275 098 | 65 150 | 8 | 6,0197 |

Обучение остановлено по validation; сохранены лучшие веса, а не последняя эпоха. Loss двух моделей нельзя напрямую использовать для выбора лучшей: направления предсказания и примеры различаются. Семантические соседи на небольшом корпусе местами шумные.

Для каждого метода экспортированы входная и контекстная матрицы 2 000 × 48, векторы документов 4 000 × 48, их PCA-проекции в 2D и метаданные. Две компоненты сохраняют около 5,6–5,8% дисперсии слов и 13,6–17,3% дисперсии документов, поэтому двумерный график отражает лишь часть структуры.

Точные результаты: [word2vec_metrics.json](word2vec_metrics.json). Графики: [CBOW — loss](cbow_loss.png), [CBOW — PCA](cbow_pca.png), [SkipGram — loss](skipgram_loss.png), [SkipGram — PCA](skipgram_pca.png).

## Экспорт и интерактивный просмотр

| Модель | Векторы слов | Контекстные векторы | Векторы документов |
| --- | --- | --- | --- |
| CBOW | [TSV](cbow_words.tsv) · [PCA](cbow_words_pca.tsv) · [metadata](cbow_words_metadata.tsv) | [TSV](cbow_context_matrix.tsv) · [PCA](cbow_context_pca.tsv) | [TSV](cbow_documents.tsv) · [PCA](cbow_documents_pca.tsv) · [metadata](cbow_documents_metadata.tsv) |
| SkipGram | [TSV](skipgram_words.tsv) · [PCA](skipgram_words_pca.tsv) · [metadata](skipgram_words_metadata.tsv) | [TSV](skipgram_context_matrix.tsv) · [PCA](skipgram_context_pca.tsv) | [TSV](skipgram_documents.tsv) · [PCA](skipgram_documents_pca.tsv) · [metadata](skipgram_documents_metadata.tsv) |

Контекстные матрицы используют metadata слов. Числовые TSV идут без заголовков, metadata — с заголовками. Число строк и конечность значений проверены при выполнении ноутбука.

TensorBoard Projector подготовлен для четырёх наборов: слова и документы каждого метода. Локальный сервер проверен через HTTP: Projector возвращает все четыре набора с ожидаемыми размерами. Запуск — по [инструкции ЛР1](../README.md#интерактивная-визуализация). Сами журналы `runs/lab1/` и веса `checkpoints/lab1/` в Git не входят и воспроизводятся ноутбуком.
