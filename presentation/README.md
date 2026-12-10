# Презентация v0.7

Основной рассказ занимает **600 секунд: 13 слайдов**, затем идут **9 резервных** для вопросов. Все 22 слайда содержат заметки и источники. Для подготовки используйте [сценарий защиты](../docs/defense-guide-v07.md): сначала объясните пример с дельта-хеджем, разницу окон и парность эксперимента, затем — результат и его ограничения. Формальные контрасты и подробные проверки остаются в резерве.

Итоговый PPTX — [deliverables/slides.pptx](../deliverables/slides.pptx); PDF — [deliverables/slides.pdf](../deliverables/slides.pdf), экспортирован из PowerPoint. Девять графиков и четыре таблицы редактируются средствами PowerPoint. Каждый график связан со встроенным Excel-файлом и содержит запись об источнике данных.

## Данные и формулы

[evidence-v07.json](evidence-v07.json) сохраняет точные копии завершённых анализов v0.7, прежних результатов и независимого аудита. Слайды не запускают симуляции и не рассчитывают новые статистические тесты. Основной график механизма показывает два сравнения из общей семьи пяти; интервалы не пересчитываются для выбранных двух. На графике адекватности показаны **медиана и центральные 95% отдельных модельных историй**, а не доверительный интервал среднего.

Формулы на слайдах подготовлены из явного LaTeX через Matplotlib mathtext/STIX: [math-v07/sources.json](math-v07/sources.json), SVG и прозрачные PNG находятся рядом. В PPTX используются изображения формул, а исходный LaTeX сохранён в альтернативном тексте. Это 17 размещённых формул; они не являются нативными объектами редактора уравнений PowerPoint. Формулы основного [отчёта на 17 страницах](../deliverables/report.pdf) набраны непосредственно в LaTeX, исходник — [docs/report-v07.tex](../docs/report-v07.tex).

## Воспроизведение

Сборка использует Node с `@oai/artifact-tool`, Python с Matplotlib и openpyxl, пакет проверок Presentations из OpenAI runtime 26.1207.11428. `ARTIFACT_TOOL_MODULE` может указывать на установленный `dist/artifact_tool.mjs`; иначе Node ищет пакет стандартно. Пути среды задаются также через `PRESENTATIONS_SKILL_DIR`, `PRESENTATION_PYTHON` и `RUNTIME_NODE_MODULES`.

Из корня проекта, при наличии завершённых проверенных результатов:

```bash
python scripts/prepare_presentation_v07.py
python scripts/render_math_v07.py
node scripts/build_presentation_v07.mjs --out build/presentation-v07
python scripts/prepare_pptx_sources_v07.py \
  build/presentation-v07/slides.pptx \
  build/presentation-v07/with-sources.pptx \
  build/presentation-v07/chart-sources.json
node scripts/finalize_presentation_v07.mjs --out build/presentation-v07-final-new
python scripts/audit_presentation_v07.py \
  --pptx build/presentation-v07-final-new/slides.pptx \
  --out build/presentation-v07-final-new/data-audit.json
```

Для превью добавьте `--render` к сборке. Финализатор использует промежуточную папку `build/presentation-v07`; для итогового файла выбирайте новую выходную папку. Генератор подготовки заново записывает evidence и тексты заметок: содержательные изменения вносите в соответствующий источник, а не только в сгенерированный JSON.

Для отчёта сначала выполните `python scripts/write_research_report_v07.py`: он подготовит Markdown, TeX для текущей папки проекта и сценарий защиты. Затем скомпилируйте `docs/report-v07.tex` через Tectonic, например `tectonic --keep-logs --outdir build/latex-report-v07-new docs/report-v07.tex` после создания выходной папки. Нужны шрифты Times New Roman и Arial. Сборку и просмотр PDF проверяют отдельно от числового аудита.

## Проверки выпуска

Проверка данных не требует Artifact Tool, PowerPoint, исходного FRED CSV или NPZ:

```bash
python -m unittest discover -s tests -v
python scripts/audit_precision_research_v07.py --out /tmp/research-v07-check.json
python scripts/audit_presentation_v07.py \
  --pptx deliverables/slides.pptx --out /tmp/presentation-v07-check.json
```

Без `--pptx` последний скрипт проверяет только источники, числа, смысл интервалов, план выступления и формулы. Полный траекторный аудит исследования запускается с `--audit-paths` при наличии локальных NPZ. Выход `/tmp` сохраняет квитанцию ранее выполненного полного аудита.

В выпуске прошли **195 тестов** и **1012 проверок презентации**, включая все 9 графиков, 9 встроенных Excel-файлов, 22 заметки и 17 формул. Наибольшее расхождение графических данных с точными значениями — **5 × 10⁻¹¹** в отображаемых единицах: это округление до 12 значащих цифр для совместимости с Excel. Квитанция — [presentation-data-v07.json](../results/verification/presentation-data-v07.json). Старый аудит v0.6 больше не является проверкой текущего выпуска; его универсальные функции чтения OOXML используются новым аудитором.

PDF экспортируется **из окончательного PPTX в Microsoft PowerPoint**. После экспорта необходимо просмотреть все 22 страницы, особенно линии интервалов и нуля, формулы, таблицы и подписи. В прежнем экспорте LibreOffice исчезали интервальные линии, поэтому успешная сборка сама по себе не подтверждает корректность PDF. Числовой аудит также не заменяет визуальную проверку.

## Оформление и происхождение

Пользовательские `Group17_Crypto_Liquidity_Presentation.pptx` и `Corwin_Schultz_HL_Spread.pptx` использованы как примеры оформления. Палитра и логотипы происходят из второго примера; чужие авторы, содержание и номер группы не переносились. Исходные пользовательские PPTX в Git не копируются.

ИИ от OpenAI помогал с исследованием, редактурой, сборкой и проверкой. Это раскрыто в проекте и не является заявлением о личном вкладе участников. Старые материалы сохранены в [архиве v0.5.1](../deliverables/archive/v0.5.1/).

Финальный PDF v0.7 проверен: 19 страниц попиксельно совпали с ранее просмотренной версией; три изменённые страницы (5, 7, 19) просмотрены заново. Все 22 слайда онлайн-версии успешно отрисованы и попиксельно совпали с локальными превью. Квитанции: `results/verification/slides-v07-qa.json` и `results/verification/live-slides-v07-qa.json`.
