import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

# --------------------------
# 1. Параметры "мира" и зрения
# --------------------------
IMG_SIZE = 300
RADIUS = 50
WINDOW_SIZE = 20        # окно взгляда 20x20
RECEPTOR_SIZE = 2       # 2x2 пикселя = 1 "колбочка"

STEP = WINDOW_SIZE      # шаг сканирования (без перекрытия)
FRAME_INTERVAL_MS = 1000  # 1 кадр в секунду

FAST_WIN_STEPS = 3      # "быстрый уровень" - 3 секунды / 3 шага
SLOW_WIN_STEPS = 9      # "медленный уровень" - 9 секунд / 9 шагов

# --------------------------
# 2. Создаем картинку с кругом
# --------------------------
y, x = np.ogrid[:IMG_SIZE, :IMG_SIZE]
center = IMG_SIZE // 2
circle_mask = (x - center) ** 2 + (y - center) ** 2 <= RADIUS ** 2

img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=float)
img[circle_mask] = 1.0  # белый круг на черном фоне (0..1)

# --------------------------
# 3. Генерируем последовательность позиций окна (сканирование)
# --------------------------
positions = []
for top in range(0, IMG_SIZE - WINDOW_SIZE + 1, STEP):
    for left in range(0, IMG_SIZE - WINDOW_SIZE + 1, STEP):
        positions.append((top, left))
num_steps = len(positions)

# --------------------------
# 4. Функция "колбочки": усреднение в 2x2 блоках
# --------------------------
def photoreceptor_response(patch, receptor_size=RECEPTOR_SIZE):
    """
    patch: окно 20x20 (float)
    receptor_size: размер блока, который видит одна "колбочка" (2x2)
    Возвращаем среднюю яркость по всем колбочкам.
    """
    h, w = patch.shape
    # обрезаем, чтобы делилось на receptor_size
    h2 = (h // receptor_size) * receptor_size
    w2 = (w // receptor_size) * receptor_size
    patch = patch[:h2, :w2]

    # группируем по receptor_size x receptor_size и усредняем
    patch_reshaped = patch.reshape(
        h2 // receptor_size, receptor_size,
        w2 // receptor_size, receptor_size
    )
    receptors = patch_reshaped.mean(axis=(1, 3))  # карта ответов "колбочек"

    # общий сигнал - среднее по всем колбочкам окна
    return receptors.mean()

# --------------------------
# 5. Буферы для сигналов
# --------------------------
raw_values = []     # "мир через окно"
fast_values = []    # быстрый уровень (3 шага)
slow_values = []    # медленный уровень (9 шагов)

# --------------------------
# 6. Настройка фигуры
# --------------------------
fig, (ax_img, ax_sig) = plt.subplots(1, 2, figsize=(10, 5))

# Левая часть: картинка + окно
ax_img.set_title("Картинка и окно взгляда")
im = ax_img.imshow(img, cmap="gray", vmin=0, vmax=1)
ax_img.set_xticks([])
ax_img.set_yticks([])

# Прямоугольник окна (будем двигать)
rect = Rectangle((0, 0), WINDOW_SIZE, WINDOW_SIZE,
                 edgecolor="red", facecolor="none", linewidth=2)
ax_img.add_patch(rect)

# Правая часть: графики сигналов
ax_sig.set_title("Сигналы: сырой, быстрый, медленный")
ax_sig.set_xlabel("Шаг сканирования")
ax_sig.set_ylabel("Яркость (0..1)")
ax_sig.set_ylim(-0.1, 1.1)

line_raw, = ax_sig.plot([], [], label="сырое окно")
line_fast, = ax_sig.plot([], [], label="быстрый (3 шага)")
line_slow, = ax_sig.plot([], [], label="медленный (9 шагов)")
ax_sig.legend()

# --------------------------
# 7. Функция обновления анимации
# --------------------------
def update(frame_idx):
    if frame_idx >= num_steps:
        return line_raw, line_fast, line_slow, rect

    top, left = positions[frame_idx]

    # Вырезаем окно 20x20
    patch = img[top:top + WINDOW_SIZE, left:left + WINDOW_SIZE]

    # Сигнал "колбочек" (черно-белый)
    raw = photoreceptor_response(patch)

    raw_values.append(raw)

    # Быстрый уровень: скользящее среднее по последним FAST_WIN_STEPS
    start_fast = max(0, len(raw_values) - FAST_WIN_STEPS)
    fast_values.append(np.mean(raw_values[start_fast:]))

    # Медленный уровень: скользящее среднее по последним SLOW_WIN_STEPS
    start_slow = max(0, len(raw_values) - SLOW_WIN_STEPS)
    slow_values.append(np.mean(raw_values[start_slow:]))

    # Обновляем положение окна
    rect.set_xy((left, top))

    # Обновляем линии на графике
    x_vals = np.arange(1, len(raw_values) + 1)
    line_raw.set_data(x_vals, raw_values)
    line_fast.set_data(x_vals, fast_values)
    line_slow.set_data(x_vals, slow_values)

    # Подгоняем ось X, чтобы росла по мере сканирования
    ax_sig.set_xlim(0, max(10, len(raw_values) + 1))

    return line_raw, line_fast, line_slow, rect

# --------------------------
# 8. Запуск анимации
# --------------------------
ani = FuncAnimation(
    fig,
    update,
    frames=num_steps,
    interval=FRAME_INTERVAL_MS,
    blit=False,
    repeat=False
)

plt.tight_layout()
plt.show()
