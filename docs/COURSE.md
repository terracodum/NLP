# Материалы курса и уточнения

Источник: [страница курса](https://wiki.pmifi.ru/disciplines/nlp), прочитана 31 октября 2026 года. Страница помечена как материалы осени 2026; её дата обновления — 30 октября 2026. Это справочный снимок, а не автоматически обновляемое зеркало.

## Организация

- [Рейтинг по дисциплине](https://docs.google.com/spreadsheets/d/1RDv2rfL3d2Cqw76HGVT7shMQTFFDnmvJj7z8pZsPpUc/edit?usp=sharing). На странице курса указана кросс-проверка между преподавателями.
- [Консультации М. Ю. Гуненкова](https://docs.google.com/document/d/12YgoDntaXiODlG3ZKIP9fA8L78O0SqXW/edit?usp=sharing).
- Расписание консультаций И. Е. Бугаенко на странице ещё не опубликовано.
- Материалы прошлых лет доступны по шаблону `/nlp/<год>`; их требования не следует автоматически переносить на текущий курс.

Содержимое рейтинга и расписания консультаций при сборе этих заметок не проверялось. Сроки сдачи и пороги оценок в прочитанном тексте страницы курса не приведены.

## Лекции

Ссылки собраны с главной страницы; сами лекции пока не разобраны.

| Раздел | Материал |
| --- | --- |
| Введение | [Предобработка текста](https://wiki.pmifi.ru/disciplines/nlp/lectures/preprocessing) |
| Введение | [Векторные представления](https://wiki.pmifi.ru/disciplines/nlp/lectures/vectorization) |
| Последовательности | [RNN, LSTM, GRU](https://wiki.pmifi.ru/disciplines/nlp/lectures/rnn-2) |
| Последовательности | [Encoder–Decoder и машинный перевод](https://wiki.pmifi.ru/disciplines/nlp/lectures/nmt-2) |
| Современные архитектуры | [Transformer](https://wiki.pmifi.ru/disciplines/nlp/lectures/transformer-2) |
| Современные архитектуры | [Transfer Learning: BERT и GPT](https://wiki.pmifi.ru/disciplines/nlp/lectures/bert-gpt-2) |
| Прикладные задачи | [Решение задач NLP](https://wiki.pmifi.ru/disciplines/nlp/lectures/problem-solving) |
| Альтернативные подходы | [SSM и Mamba](https://wiki.pmifi.ru/disciplines/nlp/lectures/ssm) |
| Альтернативные подходы | [xLSTM](https://wiki.pmifi.ru/disciplines/nlp/lectures/xlstm) |

## Данные и полезные ссылки

- [Старая таблица датасетов ЛР1 — по уточнению пользователя](https://docs.google.com/spreadsheets/d/16Lcwrexcmg3-c1h7MpIKNt3SFQHa9GE5K0j19J-qHN8/edit?usp=sharing).
- [Обращения жильцов — корпус для Word2Vec и классификации](https://drive.google.com/file/d/1oU4WZnxmOwp2isH6Sv9yAk2C_48EJQhh/view?usp=sharing). В заданиях допускаются подвыборка и альтернативный корпус.
- TinyStories: [train](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt), [validation](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt). В условии validation-файл используется как тестовая выборка.
- [Embedding Projector](https://projector.tensorflow.org/) и [TensorBoard Projector](https://www.tensorflow.org/tensorboard/tensorboard_projector_plugin?hl=ru).
- [Дополнительная лекция по Word2Vec из условий ЛР1](https://wiki.pmifi.ru/disciplines/nlp/lectures/word2vec).

При реализации ЛР1 таблица вариантов прочитана; пользователь уточнил, что она устарела и не определяет актуальный выбор данных. По указанию пользователя взяты исходные `cars.csv` и `students.csv` из прежнего проекта `ML_labs`; для Word2Vec загружен альтернативный AG News. Источники и контрольные суммы — в [манифесте ЛР1](../lab1/data_manifest.json). Корпус обращений жильцов и TinyStories не скачивались; внешние лекционные материалы пока не разобраны.

## Что требует уточнения

1. **ЛР4, ЛР5 и оптимизация LLM:** на главной странице есть названия, но нет ссылок на подробные условия. Чек-листы реализации не выдумываем.
2. **Тематическое моделирование:** условия ссылаются на новостные данные из ЛР5, но текущая ЛР5 посвящена LoRA. Нужен актуальный корпус или разъяснение преподавателя.
3. **Attention:** в опубликованной формуле коэффициентов знаменатель записан как сумма `e_j`, хотя текст называет операцию softmax. Стандартный softmax делит `exp(e_i)` на сумму `exp(e_j)`; при реализации учитывать расхождение и объяснить выбранную формулу.
4. **GPT:** запрет сформулирован как использование `nn.Transformer` «из torchtext». При выполнении следует самостоятельно собрать decoder-only модель из базовых слоёв PyTorch; точный объём запрета при необходимости уточнить.
5. **Данные ЛР1 — вопрос закрыт:** пользователь уточнил, что таблица по ссылке старая. Для работы используются указанные им `ML_labs/cars.csv` и `ML_labs/students.csv`; отсутствие студентов в старой таблице не является препятствием. Реализация и проверка выполнены на этих данных.

## Отчёт по ДЗ

- [Титульный лист для И. Е. Бугаенко](https://wiki.pmifi.ru/nlp/2026_%D1%82%D0%B8%D1%82%D1%83%D0%BB%D1%8C%D0%BD%D0%B8%D0%BA_%D0%B4%D0%B7_%D0%BD%D0%BB%D0%BF_%D0%B1%D1%83%D0%B3%D0%B0%D0%B5%D0%BD%D0%BA%D0%BE.docx).
- [Требования к оформлению отчёта](https://docs.google.com/document/d/1v6Eo8MbWTIGbj_tym6tYNhh-ubW67mMZ/edit?usp=sharing).
- [Требования к списку источников](https://docs.google.com/document/d/1aOKOH3P5UGO_pMxbL8CYWv8RMG1uGT5v/edit?usp=sharing).
- [Загрузка GigaIDE Desktop](https://gitverse.ru/features/gigaide/desktop/download/).
- [Спецификация Agent Skills](https://agentskills.io/specification).

Ссылки взяты из задания; документы нормоконтроля и титульный лист пока не изучены. Перед подготовкой отчёта их необходимо прочитать.
