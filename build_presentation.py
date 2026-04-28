# -*- coding: utf-8 -*-
"""
Скрипт добавляет слайды с промежуточными результатами
к базовой презентации "Доклад Христина, слайд_текст.pptx"
"""
import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt
from pptx.oxml.ns import qn
from lxml import etree
import os

# ── КОНСТАНТЫ СТИЛЯ ──────────────────────────────────────────────────────────
C_BG       = RGBColor(0xFF, 0xFF, 0xFF)   # фон белый
C_TITLE    = RGBColor(0x1A, 0x1A, 0x1A)   # заголовок тёмный
C_SUB      = RGBColor(0x5A, 0x66, 0x75)   # подзаголовок серо-синий
C_ACCENT   = RGBColor(0x1F, 0x5C, 0x99)   # синий акцент (шапка)
C_STRIPE2  = RGBColor(0x3A, 0x9E, 0xD4)   # голубая полоса
C_GREEN    = RGBColor(0x27, 0xAE, 0x60)   # зелёный (успех)
C_RED      = RGBColor(0xC0, 0x39, 0x2B)   # красный (провал)
C_ORANGE   = RGBColor(0xE6, 0x7E, 0x22)   # оранжевый (предупреждение)
C_LIGHT    = RGBColor(0xF0, 0xF4, 0xF8)   # светло-голубой фон ячеек

# Размеры слайда (12192000 x 6858000 EMU)
SW = 12192000
SH = 6858000


def set_bg(slide, color: RGBColor):
    """Закрашивает фон слайда."""
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, l, t, w, h, color: RGBColor):
    """Добавляет закрашенный прямоугольник (без текста)."""
    shape = slide.shapes.add_shape(1, l, t, w, h)  # MSO_SHAPE_TYPE.RECTANGLE
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def add_textbox(slide, l, t, w, h, text, font_name="Calibri",
                font_size=20, bold=False, color=C_TITLE,
                align=PP_ALIGN.LEFT, word_wrap=True):
    """Добавляет текстовое поле."""
    txb = slide.shapes.add_textbox(l, t, w, h)
    tf = txb.text_frame
    tf.word_wrap = word_wrap
    tf.auto_size = None
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return txb


def header_stripe(slide):
    """Добавляет двухцветную шапку как в оригинале."""
    add_rect(slide, 0, 0, SW, Emu(228600), C_ACCENT)
    add_rect(slide, 0, Emu(228600), SW, Emu(54864), C_STRIPE2)


def footer_text(slide, text="Повышение устойчивости распознавания номерных знаков • результаты"):
    """Добавляет подпись внизу слайда."""
    add_textbox(slide, Emu(822960), Emu(228600 + 54864 + 30000),
                Emu(10500000), Emu(200000),
                text, font_size=9, color=C_SUB)


def slide_title(slide, title, subtitle=""):
    """Заголовок + подзаголовок содержательного слайда."""
    header_stripe(slide)
    footer_text(slide)
    add_textbox(slide, Emu(822960), Emu(500000), Emu(10500000), Emu(700000),
                title, font_size=28, bold=True, color=C_TITLE)
    if subtitle:
        add_textbox(slide, Emu(822960), Emu(1200000), Emu(10500000), Emu(400000),
                    subtitle, font_size=16, bold=False, color=C_SUB)


def add_desc_slide(prs, layout, paragraphs):
    """Добавляет слайд-описание в стиле оригинала (прямоугольник без заливки, 24pt)."""
    from lxml import etree
    sl = prs.slides.add_slide(layout)
    set_bg(sl, C_BG)

    # Собираем весь текст в одну строку с абзацами
    text = "\n\n".join(paragraphs)

    # Создаём прямоугольник без заливки (как в оригинале)
    shape = sl.shapes.add_shape(1, Emu(382385), Emu(1100000), Emu(11604568), Emu(4600000))
    shape.fill.background()   # прозрачный фон
    shape.line.fill.background()

    tf = shape.text_frame
    tf.word_wrap = True

    first = True
    for para_text in paragraphs:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
            # пустая строка-разделитель между абзацами
            empty = tf.add_paragraph()
        run = p.add_run()
        run.text = para_text
        # Явно задаём параметры как в оригинале: sz=2400, lang=ru-RU
        rPr = run._r.get_or_add_rPr()
        rPr.set("lang", "ru-RU")
        rPr.set("sz", "2400")
        rPr.set("dirty", "0")
    return sl


def add_bullet_block(slide, l, t, w, h, title, bullets, title_color=C_ACCENT,
                     bullet_color=C_TITLE, font_size=14, title_size=16):
    """Добавляет блок с заголовком и пунктами."""
    # Заголовок блока
    add_textbox(slide, l, t, w, Emu(350000),
                title, font_size=title_size, bold=True, color=title_color)
    # Текст пунктов
    txb = slide.shapes.add_textbox(l, t + Emu(350000), w, h - Emu(350000))
    tf = txb.text_frame
    tf.word_wrap = True
    first = True
    for bullet in bullets:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(3)
        run = p.add_run()
        run.text = "▸  " + bullet
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.color.rgb = bullet_color


def add_table(slide, l, t, w, headers, rows, col_widths=None,
              header_bg=C_ACCENT, row_alt=C_LIGHT):
    """Добавляет таблицу данных."""
    from pptx.util import Pt
    ncols = len(headers)
    nrows = len(rows) + 1  # +1 для заголовков

    # Высота строки
    row_h = Emu(380000)
    total_h = row_h * nrows

    tbl = slide.shapes.add_table(nrows, ncols, l, t, w, total_h).table

    # Ширины колонок
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Emu(cw)

    def _cell(row, col, text, bg=None, bold=False, fs=12, align=PP_ALIGN.CENTER, clr=None):
        cell = tbl.cell(row, col)
        cell.text = ""
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = "Calibri"
        run.font.size = Pt(fs)
        run.font.bold = bold
        if clr:
            run.font.color.rgb = clr
        else:
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if bg == header_bg else C_TITLE
        if bg:
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg

    # Заголовки
    for j, h in enumerate(headers):
        _cell(0, j, h, bg=header_bg, bold=True, fs=12)

    # Данные
    for i, row in enumerate(rows):
        bg = row_alt if i % 2 == 0 else C_BG
        for j, val in enumerate(row):
            _cell(i + 1, j, str(val), bg=bg, fs=11, clr=C_TITLE)

    return tbl


# ── ЗАГРУЗКА БАЗОВОЙ ПРЕЗЕНТАЦИИ ─────────────────────────────────────────────
src = r'c:\work\17.02\Доклад Христина, слайд_текст.pptx'
dst = r'c:\work\17.02\Доклад_с_результатами.pptx'

prs = Presentation(src)
blank_layout = prs.slide_layouts[0]  # единственный макет DEFAULT

print(f"Загружено {len(prs.slides)} слайдов из базовой презентации")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  РАЗДЕЛ: ПРОМЕЖУТОЧНЫЕ РЕЗУЛЬТАТЫ                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ─── РАЗДЕЛИТЕЛЬ ─────────────────────────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_ACCENT)
add_textbox(sl, Emu(SW//2 - 3500000), Emu(SH//2 - 700000),
            Emu(7000000), Emu(1000000),
            "РЕЗУЛЬТАТЫ ИССЛЕДОВАНИЯ",
            font_size=38, bold=True,
            color=RGBColor(0xFF, 0xFF, 0xFF),
            align=PP_ALIGN.CENTER)
add_textbox(sl, Emu(SW//2 - 3500000), Emu(SH//2 + 300000),
            Emu(7000000), Emu(500000),
            "Промежуточные итоги • Эволюция подхода • Финальные метрики",
            font_size=18,
            color=RGBColor(0xB3, 0xD1, 0xFF),
            align=PP_ALIGN.CENTER)


# Описание к разделительному слайду
add_desc_slide(prs, blank_layout, [
    "В этом разделе представлены фактические результаты, полученные в ходе исследования. "
    "Работа прошла несколько этапов: первая попытка с CRNN-архитектурой, смена архитектуры на TrOCR "
    "и систематическое ablation-исследование устойчивости к деградациям.",
    "Каждый показанный далее результат воспроизводим: зафиксированы seed, сплиты данных, "
    "версии библиотек и конфигурации экспериментов."
])

# ─── СЛАЙД: ПЕРВАЯ ПОПЫТКА — CRNN ─────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Попытка №1: CRNN — почему не сработало",
    "Первый этап: CRNN (Convolutional RNN + CTC Loss)")

add_bullet_block(sl, Emu(822960), Emu(1700000), Emu(5200000), Emu(4600000),
    "Архитектура",
    ["ResNet18 + BiLSTM + CTC Loss",
     "Image: 32×128 пикселей",
     "Charset: 36 символов (0-9, A-Z) + blank",
     "8.3M параметров"],
    title_color=C_ACCENT)

add_bullet_block(sl, Emu(6300000), Emu(1700000), Emu(5400000), Emu(4600000),
    "Проведённые эксперименты (4 варианта)",
    ["Комбинированный датасет 3 119 изобр → 0% accuracy (15 эпох)",
     "Только Roboflow 862 изобр → 0% accuracy (25 эпох)",
     "Низкий LR 3e-5 → 0% accuracy (30 эпох)",
     "Стандартный CRNN 100×32 → 0% accuracy (20 эпох)"],
    title_color=C_RED)

# Диагноз
add_textbox(sl, Emu(822960), Emu(5800000), Emu(10800000), Emu(700000),
    "Диагноз: CTC Loss ≈ 12.03 → модель вырождается в BLANK-only предсказания. "
    "Градиенты исчезают на длинных последовательностях. Фундаментальная архитектурная проблема.",
    font_size=13, color=C_RED)


add_desc_slide(prs, blank_layout, [
    "Первым кандидатом была архитектура CRNN: свёрточный энкодер ResNet18, двунаправленный LSTM и CTC Loss — "
    "классическое решение для OCR-задач. Были проведены четыре независимых эксперимента: "
    "с разными датасетами, learning rate и конфигурациями модели.",
    "Все четыре эксперимента дали 0% exact match. Модель неизменно деградировала до предсказания только токена BLANK. "
    "CTC Loss при этом составлял 12.03 — высокое значение, указывающее на то, что модель нашла "
    "тривиальное решение вместо обучения распознаванию последовательностей.",
    "Вывод: фундаментальная архитектурная проблема, не устраняемая подбором гиперпараметров. "
    "Принято решение о переходе на seq2seq архитектуру."
])

# ─── СЛАЙД: ДИАГНОСТИКА CRNN ───────────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Диагностика проблемы CRNN",
    "Анализ сбоев и принятие решения о смене архитектуры")

# Таблица экспериментов CRNN
headers = ["Конфигурация", "Датасет", "Эпох", "Результат", "Статус"]
rows = [
    ["Комбинированный",         "3 119 изобр.",  "15",  "0% Exact Match",  "❌ ПРОВАЛ"],
    ["Только Roboflow",          "862 изобр.",    "25",  "0% Exact Match",  "❌ ПРОВАЛ"],
    ["Низкий LR (3e-5)",         "862 изобр.",    "30",  "0% Exact Match",  "❌ ПРОВАЛ"],
    ["Стандартный (100×32)",     "862 изобр.",    "20",  "0% Exact Match",  "❌ ПРОВАЛ"],
]
add_table(sl, Emu(822960), Emu(1700000), Emu(10800000),
          headers, rows,
          col_widths=[2800000, 2200000, 1400000, 2500000, 1900000])

add_textbox(sl, Emu(822960), Emu(4900000), Emu(10800000), Emu(300000),
    "Причины провала CRNN:", font_size=14, bold=True, color=C_ACCENT)

add_bullet_block(sl, Emu(822960), Emu(5200000), Emu(5300000), Emu(1400000),
    "", ["CTC Loss не учитывает структуру последовательности",
         "Исчезновение градиентов при длинных текстах",
         "Модель находит тривиальное решение — предсказывать BLANK"],
    title_color=C_TITLE, font_size=12)

add_bullet_block(sl, Emu(6300000), Emu(5200000), Emu(5200000), Emu(1400000),
    "", ["Увеличение архитектуры (14.5M параметров) не помогло",
         "Аугментации не устранили проблему градиентов",
         "Решение: переход на seq2seq архитектуру"],
    title_color=C_TITLE, font_size=12)


add_desc_slide(prs, blank_layout, [
    "Диагностика подтвердила: проблема не в данных и не в гиперпараметрах. "
    "CTC Loss не учитывает структуру символьной последовательности — при длинных последовательностях "
    "градиенты исчезают и модель находит тривиальное решение: предсказывать BLANK на каждом шаге.",
    "Дополнительная попытка увеличить архитектуру до 14.5M параметров и добавить аугментации "
    "не изменила ситуацию — проблема лежит глубже.",
    "Решение: полный отказ от CRNN и переход на современную seq2seq архитектуру, "
    "где декодер явно моделирует условную вероятность каждого следующего символа."
])

# ─── СЛАЙД: ВЫБОР TROCR ───────────────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Выбор архитектуры: сравнение альтернатив",
    "Систематический анализ 5 кандидатов после отказа от CRNN")

headers = ["Модель", "Тип", "Pre-trained", "Сложность уст.", "Решение"]
rows = [
    ["TrOCR (Microsoft)",  "Vision Enc-Dec (ViT+GPT2)",  "✅ Да",   "⭐⭐⭐⭐⭐",  "✅ Выбрана"],
    ["PaddleOCR",          "CTC + Attention",             "✅ Да",   "⭐⭐⭐⭐⭐",  "❌ Сложная уст. на Windows"],
    ["PARSeq",             "Permutation Language Model",   "✅ Да",   "⭐⭐⭐⭐",   "❌ TrOCR проще"],
    ["EasyOCR",            "CRNN + LSTM",                  "✅ Да",   "⭐⭐⭐",     "❌ Уже проверен — CRNN"],
    ["Attention OCR",      "CNN + Attention",               "⚠️ Нет", "⭐⭐⭐",     "❌ Устаревший"],
]
add_table(sl, Emu(822960), Emu(1700000), Emu(10800000),
          headers, rows,
          col_widths=[2600000, 3200000, 1800000, 1800000, 1400000])

add_textbox(sl, Emu(822960), Emu(5100000), Emu(10800000), Emu(250000),
    "Почему TrOCR:", font_size=14, bold=True, color=C_ACCENT)

add_bullet_block(sl, Emu(822960), Emu(5400000), Emu(5200000), Emu(1200000),
    "", ["Pre-trained на рукописном тексте (1.33 GB)",
         "Seq2Seq — нативная поддержка последовательностей",
         "Нет проблемы исчезновения градиентов (CTC)"],
    title_color=C_TITLE, font_size=12)

add_bullet_block(sl, Emu(6300000), Emu(5400000), Emu(5200000), Emu(1200000),
    "", ["Hugging Face — простая интеграция",
         "Отличная документация и сообщество",
         "ViT Encoder надёжно кодирует изображения"],
    title_color=C_TITLE, font_size=12)


add_desc_slide(prs, blank_layout, [
    "Были систематически рассмотрены пять альтернативных архитектур. "
    "TrOCR выбран как единственный вариант, объединяющий все ключевые требования: "
    "наличие pre-trained весов, seq2seq подход без CTC, простую интеграцию через Hugging Face.",
    "PaddleOCR показал высокий рейтинг, но имел сложности с установкой на Windows. "
    "PARSeq — хорошая альтернатива, однако TrOCR имеет более зрелую документацию. "
    "Attention OCR — устаревшая архитектура без pre-trained весов для наших задач.",
    "Ключевой фактор выбора: модель microsoft/trocr-base-handwritten уже предобучена на задаче "
    "распознавания текста, что даёт хорошую инициализацию весов для fine-tuning на российских номерах."
])

# ─── СЛАЙД: АРХИТЕКТУРА TROCR ─────────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Архитектура TrOCR: Vision Encoder–Decoder",
    "microsoft/trocr-base-handwritten, fine-tuned на российских номерах")

# Блок архитектуры
blocks = [
    ("Входное изображение", "произвольный размер", Emu(1200000), C_ACCENT),
    ("ViT Image Processor", "224×224, нормализация", Emu(2400000), RGBColor(0x28, 0x7E, 0xBE)),
    ("Vision Encoder (ViT)", "Transformer, 12 слоёв", Emu(3600000), RGBColor(0x1A, 0x9E, 0x9E)),
    ("Decoder (GPT-2 style)", "Cross-attention", Emu(4800000), RGBColor(0x16, 0xA0, 0x85)),
    ("Выходные токены → текст", "max_length=10, beam search", Emu(6000000), C_GREEN),
]
for label, desc, top, color in blocks:
    add_rect(sl, Emu(3800000), top, Emu(4500000), Emu(800000), color)
    add_textbox(sl, Emu(3800000), top + Emu(80000), Emu(4500000), Emu(400000),
                label, font_size=14, bold=True,
                color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.CENTER)
    add_textbox(sl, Emu(3800000), top + Emu(430000), Emu(4500000), Emu(300000),
                desc, font_size=12,
                color=RGBColor(0xCC, 0xEE, 0xFF), align=PP_ALIGN.CENTER)

# Параметры конфигурации
add_textbox(sl, Emu(9000000), Emu(1600000), Emu(2600000), Emu(300000),
    "Параметры обучения:", font_size=12, bold=True, color=C_ACCENT)
params = [
    "LR: 5e-5  |  Warmup: 100",
    "Batch: 8  |  Epochs: 15",
    "Optimizer: AdamW",
    "Mixed Precision: FP16",
    "GPU: RTX 5060 (8 GB)",
    "Beam search: 4 beams",
]
y = Emu(1950000)
for p in params:
    add_textbox(sl, Emu(9000000), y, Emu(2800000), Emu(280000),
                p, font_size=11, color=C_TITLE)
    y += Emu(290000)


add_desc_slide(prs, blank_layout, [
    "TrOCR использует Vision Encoder–Decoder архитектуру: ViT-энкодер преобразует изображение "
    "224×224 в последовательность патч-эмбеддингов, GPT-2 декодер авторегрессионно генерирует "
    "выходной текст токен за токеном.",
    "В отличие от CTC-подхода, декодер явно учитывает контекст уже предсказанных символов, "
    "что устраняет проблему исчезновения градиентов и trivial BLANK-решения.",
    "Параметры обучения выбраны консервативно: LR=5e-5 с разогревом, AdamW, FP16 для экономии памяти GPU. "
    "Beam search с 4 лучами повышает качество inference без дополнительного обучения."
])

# ─── СЛАЙД: ПЕРВЫЕ РЕЗУЛЬТАТЫ TROCR ───────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Первые результаты TrOCR: динамика обучения",
    "15 эпох на Roboflow Russian License Plates (862 train / 185 val / 185 test)")

# Таблица по эпохам
headers = ["Epoch", "Val Loss", "Val Exact Match", "Val CER", "Примечание"]
rows = [
    ["1",   "0.9743", "54.59%", "19.28%", "Старт обучения"],
    ["2",   "0.9411", "51.89%", "18.11%", ""],
    ["4",   "0.8571", "62.16%", "15.41%", "Первый скачок"],
    ["6",   "0.7945", "68.65%", "13.87%", "↑ Устойчивый рост"],
    ["8",   "0.8336", "70.81%", "12.43%", ""],
    ["10",  "0.8032", "72.97%", "11.35%", ""],
    ["12",  "0.8775", "73.51%", "11.35%", ""],
    ["14",  "0.8976", "75.68%", "10.54%", "★ Best checkpoint"],
    ["15",  "0.9029", "75.68%", "10.54%", "Без улучшений"],
]
add_table(sl, Emu(822960), Emu(1700000), Emu(10800000),
          headers, rows,
          col_widths=[1100000, 1700000, 2800000, 1800000, 3400000])

add_textbox(sl, Emu(822960), Emu(5850000), Emu(10800000), Emu(600000),
    "Итог базового обучения:  Test Exact Match = 80.00%  |  Test CER = 9.64%  "
    "|  Время обучения: 16 мин 10 сек (RTX 5060)",
    font_size=14, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)


add_desc_slide(prs, blank_layout, [
    "Уже с первой эпохи модель показала 54.59% val exact match — качественный старт благодаря "
    "pre-trained весам. К четвёртой эпохе произошёл скачок до 62%, после шестой — устойчивый "
    "рост выше 68%.",
    "Лучший checkpoint достигнут на эпохе 14: val EM = 75.68%, val CER = 10.54%. "
    "Пятнадцатая эпоха не улучшила результат, что говорит о сходимости модели.",
    "Важное наблюдение: val loss не монотонно убывает — характерное поведение для seq2seq-моделей "
    "с beam search evaluation. Ориентируемся на exact match как на основную метрику."
])

# ─── СЛАЙД: ТЕСТОВЫЕ РЕЗУЛЬТАТЫ BASELINE ──────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Итоговые метрики baseline (Test Set)",
    "185 изображений, seed=42, без дополнительной обработки")

# Крупные KPI
kpis = [
    ("80.00%",  "Exact Match",        "148 из 185 номеров"),
    ("9.64%",   "Character Error Rate","~0.67 ошибки на номер"),
    ("16 мин",  "Время обучения",     "RTX 5060 Laptop (8 GB)"),
    ("240×",    "Ускорение vs CPU",   "GPU vs ~4 часа на CPU"),
]
x0 = Emu(600000)
dx = Emu(2900000)
for kpi, label, desc in kpis:
    add_rect(sl, x0, Emu(1700000), Emu(2600000), Emu(1500000), C_ACCENT)
    add_textbox(sl, x0 + Emu(50000), Emu(1800000), Emu(2500000), Emu(700000),
                kpi, font_size=36, bold=True,
                color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.CENTER)
    add_textbox(sl, x0 + Emu(50000), Emu(2500000), Emu(2500000), Emu(400000),
                label, font_size=13, bold=True,
                color=RGBColor(0xB3, 0xD1, 0xFF), align=PP_ALIGN.CENTER)
    add_textbox(sl, x0, Emu(3300000), Emu(2600000), Emu(350000),
                desc, font_size=11, color=C_SUB, align=PP_ALIGN.CENTER)
    x0 += dx

# Примеры предсказаний
add_textbox(sl, Emu(822960), Emu(3800000), Emu(5000000), Emu(300000),
    "✅ Примеры правильных (80%):", font_size=13, bold=True, color=C_GREEN)
correct = ["Y552BC → Y552BC ✓", "H550MT → H550MT ✓",
           "H781AA → H781AA ✓", "H400HB → H400HB ✓"]
for i, ex in enumerate(correct):
    add_textbox(sl, Emu(822960), Emu(4140000) + Emu(i * 320000),
                Emu(4500000), Emu(280000),
                ex, font_size=12, color=C_TITLE)

add_textbox(sl, Emu(6200000), Emu(3800000), Emu(5500000), Emu(300000),
    "❌ Пример ошибки (20%):", font_size=13, bold=True, color=C_RED)
add_textbox(sl, Emu(6200000), Emu(4140000), Emu(5500000), Emu(280000),
    "Предсказано: E098MM  |  Истина: H509HA", font_size=12, color=C_RED)
add_textbox(sl, Emu(6200000), Emu(4460000), Emu(5500000), Emu(600000),
    "Причина: визуальные близнецы  H→E, 5→0, 0→8, H→M\n"
    "Топ путаниц: P↔Y, 7↔4, H↔M, 1↔0, O→H",
    font_size=12, color=C_ORANGE)


add_desc_slide(prs, blank_layout, [
    "Финальная оценка на отложенном тестовом наборе из 185 изображений дала 80.00% exact match "
    "и CER 9.64%. Это означает, что в среднем примерно 0.67 ошибки на 7-символьный номер.",
    "Скорость обучения составила 16 минут 10 секунд на GPU RTX 5060 — против ≈4 часов на CPU. "
    "Ускорение в 240 раз делает итеративные эксперименты практически осуществимыми.",
    "Типичные ошибки связаны с визуально похожими символами: H↔E, 0↔O, 8↔B. "
    "Около 10% всех предсказаний содержат ровно одну ошибку символа — потенциал для улучшения "
    "через постобработку или специальный loss."
])

# ─── СЛАЙД: АБЛАЦИЯ — ПРОТОКОЛ ────────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Ablation Research: протокол оценки устойчивости",
    "41 сценарий × 185 сэмплов — систематическое сравнение 8 конфигураций")

add_bullet_block(sl, Emu(822960), Emu(1700000), Emu(5200000), Emu(2200000),
    "Конфигурации (8 вариантов абляций)",
    ["baseline — без обработки",
     "pre_only — CLAHE + denoise + sharpen",
     "aug_only — деградации как train-аугментации",
     "post_only — charset filter + format regex",
     "pre_aug — предобработка + аугментации",
     "aug_post — аугментации + постобработка",
     "pre_post — предобработка + постобработка",
     "pre_aug_post — все блоки"],
    title_color=C_ACCENT, font_size=12)

add_bullet_block(sl, Emu(6300000), Emu(1700000), Emu(5400000), Emu(2200000),
    "Протокол деградаций (41 сценарий)",
    ["clean — без деградаций (контроль)",
     "12 типов × 3 уровня = 36 одиночных сценариев",
     "4 смешанных: urban_night, highway_rain,",
     "  parking_lowres, extreme",
     "Метрика: mean_EM (равновесное среднее по всем 41)"],
    title_color=C_ACCENT, font_size=12)

add_textbox(sl, Emu(822960), Emu(4000000), Emu(10800000), Emu(280000),
    "12 деградаций:", font_size=13, bold=True, color=C_ACCENT)

degs = ["low_light", "low_contrast", "gaussian_noise", "salt_pepper",
        "motion_blur", "defocus_blur", "downscale", "jpeg_artifacts",
        "glare", "rain", "fog", "snow"]
add_textbox(sl, Emu(822960), Emu(4300000), Emu(10800000), Emu(300000),
    "  •  ".join(degs), font_size=12, color=C_TITLE)

add_textbox(sl, Emu(822960), Emu(4700000), Emu(10800000), Emu(260000),
    "Уровни: easy / medium / hard  |  Размер: 185 сэмплов на сценарий  |  seed=42",
    font_size=12, color=C_SUB)


add_desc_slide(prs, blank_layout, [
    "После получения baseline запущено систематическое ablation-исследование. "
    "Протокол деградаций включает 12 типов, каждый с тремя уровнями тяжести (easy / medium / hard), "
    "плюс четыре смешанных сценария — итого 41 сценарий тестирования.",
    "Каждая из 8 конфигураций прогонялась по всем 41 сценариям на одном и том же тестовом наборе "
    "из 185 изображений. Основная метрика — mean_EM: равновесное среднее exact match по всем сценариям.",
    "Такой дизайн позволяет честно сравнить методы: не только на чистых данных (что легко), "
    "но и на деградированных сценариях разной тяжести — что близко к реальным условиям съёмки."
])

# ─── СЛАЙД: АБЛАЦИЯ — РЕЗУЛЬТАТЫ ──────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Ablation Research: сводные результаты",
    "mean_EM = равновесное среднее Exact Match по всем 41 сценариям деградаций")

headers = ["Эксперимент", "mean_EM", "clean_EM", "easy_EM", "med_EM", "hard_EM", "vs baseline"]
rows = [
    ["aug_only ★",       "66.10%", "79.46%", "76.17%", "68.96%", "56.94%", "+11.9% 🏆"],
    ["aug_post",         "65.35%", "76.22%", "73.33%", "68.74%", "57.39%", "+10.7%"],
    ["pre_aug",          "61.94%", "74.59%", "71.08%", "65.63%", "52.97%", "+4.9%"],
    ["pre_aug_post",     "61.31%", "71.89%", "68.56%", "64.73%", "54.28%", "+3.8%"],
    ["production_v1",   "60.32%", "69.73%", "67.79%", "63.33%", "53.20%", "+2.1%"],
    ["baseline (ref)",   "59.06%", "80.00%", "71.61%", "61.76%", "48.38%", "—"],
    ["post_only",        "59.05%", "80.00%", "71.58%", "61.76%", "48.38%", "~0.0%"],
    ["pre_post",         "57.25%", "77.84%", "69.63%", "60.09%", "46.71%", "−3.1%"],
    ["pre_only",         "55.62%", "76.22%", "68.15%", "57.93%", "45.41%", "−5.8%"],
]
add_table(sl, Emu(822960), Emu(1700000), Emu(10800000),
          headers, rows,
          col_widths=[2200000, 1500000, 1600000, 1500000, 1500000, 1500000, 1000000])


add_desc_slide(prs, blank_layout, [
    "Результаты ablation показали явного победителя: aug_only даёт +11.9% mean_EM относительно базового "
    "варианта без обработки. Это подтверждает гипотезу исследования: обучение с аугментациями "
    "деградациями — наиболее эффективный способ повышения устойчивости.",
    "Обратная сторона: clean_EM снижается с 80.0% до 79.5% при aug_only. "
    "Это приемлемый компромисс: потеря 0.5% на идеальных условиях даёт +11.9% на реальных.",
    "Три из восьми конфигураций показали результат хуже baseline: pre_only (−5.8%), pre_post (−3.1%), "
    "что свидетельствует о distribution shift при применении предобработки во время inference."
])

# ─── СЛАЙД: КЛЮЧЕВЫЕ ВЫВОДЫ АБЛАЦИИ ──────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Ключевые выводы ablation study",
    "Что реально работает — и почему это важно для методологии")

add_bullet_block(sl, Emu(822960), Emu(1700000), Emu(5200000), Emu(2400000),
    "✅ Что РАБОТАЕТ",
    ["Train-time аугментация деградациями (aug_only)",
     "→ единственный компонент с +11.9% mean_EM",
     "→ Модель обучается «видеть» реальные ухудшения",
     "aug_post комбинирует эффект: +10.7%",
     "Аугментации переносимы на 12 типов деградаций"],
    title_color=C_GREEN, bullet_color=C_TITLE, font_size=13)

add_bullet_block(sl, Emu(6300000), Emu(1700000), Emu(5400000), Emu(2400000),
    "❌ Что НЕ РАБОТАЕТ / ВРЕДИТ",
    ["Inference-препроцессинг (pre_only): −5.8%",
     "→ вызывает distribution shift",
     "Постобработка (post_only): ~0.0%",
     "→ baseline уже даёт чистый UPPERCASE",
     "→ post_changed_rate = 0.013% (практически no-op)",
     "pre_post: −3.1% (комбо двух негативных)"],
    title_color=C_RED, bullet_color=C_TITLE, font_size=13)

add_textbox(sl, Emu(822960), Emu(4300000), Emu(10800000), Emu(280000),
    "Компромисс устойчивости:", font_size=14, bold=True, color=C_ORANGE)

add_textbox(sl, Emu(822960), Emu(4600000), Emu(10800000), Emu(600000),
    "При aug_only: clean_EM снижается с 80.0% → 79.5% (−0.5%) при росте mean_EM +11.9%\n"
    "Вывод: обучение с аугментациями деградациями — обоснованный и отлаженный компромисс.",
    font_size=13, color=C_TITLE)


add_desc_slide(prs, blank_layout, [
    "Ключевые выводы ablation study напрямую подтверждают гипотезу исследования об эффектах на разных "
    "этапах пайплайна.",
    "Первый вывод: train-time аугментация деградациями — единственный компонент, дающий значимый прирост. "
    "Модель «учится видеть» деградации, и этот навык переносится на все 12 типов в тестовом протоколе.",
    "Второй вывод: инференс-препроцессинг вреден для данной архитектуры, потому что TrOCR "
    "уже обучен на нормализованных входах. Дополнительные преобразования создают distribution shift.",
    "Третий вывод: постобработка — доказанный no-op. Модель уже выдаёт чистый UPPERCASE без пробелов, "
    "поэтому правила фильтрации почти никогда не срабатывают (post_changed_rate = 0.013%)."
])

# ─── СЛАЙД: СЛАБЫЕ МЕСТА МОДЕЛИ ──────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Слабые места: деградации, с которыми модель работает хуже",
    "Анализ производительности по типам деградаций (production_v1, hard)")

headers = ["Деградация", "EM (hard)", "Приоритет", "Причина"]
rows = [
    ["motion_blur",   "20.5%", "🔴 Критично",   "Полная потеря чётких границ символов"],
    ["snow",          "35.7%", "🟠 Высокий",    "Засветка и потеря структуры номера"],
    ["rain",          "36.8%", "🟠 Высокий",    "Вертикальные полосы перекрывают символы"],
    ["downscale",     "44.9%", "🟡 Средний",    "Потеря деталей при сильном уменьшении"],
    ["salt_pepper",   "51.4%", "🟡 Средний",    "Шум маскирует тонкие части букв"],
    ["jpeg_artifacts","57.3%", "🟢 Низкий",     "Модель гибко обрабатывает блочность"],
    ["gaussian_noise","60.1%", "🟢 Низкий",     "Хорошо компенсируется aug_only"],
    ["low_light",     "62.4%", "🟢 Низкий",     "Гамма-деградация хорошо покрыта"],
]
add_table(sl, Emu(822960), Emu(1700000), Emu(10800000),
          headers, rows,
          col_widths=[2400000, 1800000, 2000000, 4600000])

add_textbox(sl, Emu(822960), Emu(5600000), Emu(10800000), Emu(600000),
    "Топ путаниц символов: P↔Y  |  7↔4  |  H↔M  |  1↔0  |  O→H  — все визуальные близнецы\n"
    "~10% всех предсказаний исправимы одиночной заменой символа (ED=1)",
    font_size=13, color=C_ORANGE)


add_desc_slide(prs, blank_layout, [
    "Помимо общих результатов, проведён анализ конкретных деградаций, с которыми модель справляется "
    "хуже всего. Критически слабое место — motion_blur hard: EM всего 20.5%. "
    "При сильном смазе движения границы символов полностью размываются.",
    "Снег и дождь при высокой интенсивности также критичны: 35.7% и 36.8% соответственно. "
    "Снег засвечивает изображение, дождь создаёт вертикальные полосы, перекрывающие символы.",
    "На уровне символов выявлены типичные визуальные близнецы: P↔Y, 7↔4, H↔M, 1↔0, O→H. "
    "Около 10% всех ошибок содержат ровно одну замену символа — их потенциально можно исправить "
    "через language model или контекстный postprocessing."
])

# ─── СЛАЙД: ИТОГ — ВЫПОЛНЕНИЕ ДОРОЖНОЙ КАРТЫ ─────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_BG)
slide_title(sl,
    "Выполнение дорожной карты",
    "Статус каждого этапа из исходного плана исследования")

headers = ["Этап", "Задача", "Статус", "Результат"]
rows = [
    ["1. Baseline",        "Фиксация сплитов, метрик, датасета",         "✅ Выполнен",  "TrOCR 80% EM, CER 9.64%"],
    ["2. Протокол",        "Формализация деградаций, 41 сценарий",        "✅ Выполнен",  "12 деградаций × 3 уровня + 4 смешанных"],
    ["3. Эксперименты",    "Абляции: pre / aug / post",                   "✅ Выполнен",  "8 конфигураций, 41 сценарий каждая"],
    ["4. Комбинации",      "Поиск лучшей «сетки»",                       "✅ Выполнен",  "aug_only = лучший рецепт (+11.9%)"],
    ["5. Артефакты",       "Протокол, сравнение, рецептура, best модель", "✅ Выполнен",  "Отчёт, конфиги, чекпоинты сохранены"],
]
add_table(sl, Emu(822960), Emu(1700000), Emu(10800000),
          headers, rows,
          col_widths=[2000000, 3400000, 2000000, 3400000])

# Итоговый вывод
add_rect(sl, Emu(822960), Emu(4900000), Emu(10800000), Emu(1500000),
         RGBColor(0xE8, 0xF5, 0xE9))
add_textbox(sl, Emu(1000000), Emu(4950000), Emu(10500000), Emu(350000),
    "Итоговый «best recipe»: aug_only", font_size=16, bold=True, color=C_GREEN)
add_textbox(sl, Emu(1000000), Emu(5320000), Emu(10500000), Emu(850000),
    "Train-time аугментация деградациями обеспечивает максимальную устойчивость (+11.9% mean_EM)\n"
    "при минимальной потере качества на чистых данных (−0.5% clean_EM).\n"
    "Инференс-препроцессинг и постобработка — доказанные no-op или вредят для данной задачи.",
    font_size=13, color=C_TITLE)


add_desc_slide(prs, blank_layout, [
    "Все пять этапов дорожной карты, заявленных на момент первого доклада, выполнены.",
    "Baseline зафиксирован: TrOCR достиг 80% exact match за 16 минут обучения. "
    "Протокол деградаций формализован и реализован: 41 воспроизводимый сценарий. "
    "Абляционные эксперименты проведены по всем 8 конфигурациям.",
    "Лучший рецепт определён: aug_only — train-time аугментация деградациями. "
    "Прирост +11.9% mean_EM при потере всего 0.5% clean_EM. "
    "Все артефакты сохранены: конфиги, чекпоинты, отчёты, воспроизводимые скрипты.",
    "Исследование подтвердило рабочую гипотезу: максимальный прирост устойчивости достигается "
    "не одним методом, а пониманием, какой этап пайплайна даёт реальный эффект."
])

# ─── ЗАВЕРШАЮЩИЙ СЛАЙД ────────────────────────────────────────────────────
sl = prs.slides.add_slide(blank_layout)
set_bg(sl, C_ACCENT)
add_textbox(sl, Emu(SW//2 - 4000000), Emu(SH//2 - 1200000),
            Emu(8000000), Emu(800000),
            "Спасибо за внимание",
            font_size=40, bold=True,
            color=RGBColor(0xFF, 0xFF, 0xFF),
            align=PP_ALIGN.CENTER)
add_textbox(sl, Emu(SW//2 - 4000000), Emu(SH//2 - 200000),
            Emu(8000000), Emu(500000),
            "Повышение устойчивости распознавания номерных знаков\nв деградированных изображениях",
            font_size=18,
            color=RGBColor(0xB3, 0xD1, 0xFF),
            align=PP_ALIGN.CENTER)

summary_items = [
    "TrOCR: Test EM = 80%  |  CER = 9.64%",
    "Лучший рецепт: aug_only (+11.9% mean_EM)",
    "Протокол: 12 деградаций × 3 уровня = 41 сценарий",
    "Автор: Александрийская Христина  •  Дата: 27.02.2026",
]
y = Emu(SH//2 + 400000)
for item in summary_items:
    add_textbox(sl, Emu(SW//2 - 4000000), y, Emu(8000000), Emu(300000),
                item, font_size=14,
                color=RGBColor(0xFF, 0xFF, 0xFF),
                align=PP_ALIGN.CENTER)
    y += Emu(330000)


# ── СОХРАНЕНИЕ ────────────────────────────────────────────────────────────────
prs.save(dst)
print(f"\n✅ Презентация сохранена: {dst}")
print(f"   Итоговое количество слайдов: {len(prs.slides)}")
