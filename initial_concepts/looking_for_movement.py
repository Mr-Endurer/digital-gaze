import random

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


# ============================================================
# 1. Класс мира (без изменений)
# ============================================================
class World:
    def __init__(self, img_size=300, radius_outer=50, radius_white=20):
        self.img_size = img_size
        self.radius_outer = radius_outer
        self.radius_white = radius_white

        # Время мира
        self.time = 0.0

        # Базовый центр (геометрический центр экрана)
        self.center_x0 = img_size / 2.0
        self.center_y0 = img_size / 2.0

        # Текущий центр круга (плавающий)
        self.center_x = self.center_x0
        self.center_y = self.center_y0

        # Амплитуда движения (на сколько пикселей от центра можно отклоняться)
        self.center_amp_x = img_size / 1.7
        self.center_amp_y = img_size / 1.7

        # «скорость» колебаний по x и y (чем меньше, тем плавнее)
        self.center_omega_x = 2.3
        self.center_omega_y = 2.2

        # Первичное изображение
        self.img = self._build_image()

    def _build_image(self):
        IMG_SIZE = self.img_size
        y, x = np.ogrid[:IMG_SIZE, :IMG_SIZE]

        # Используем плавающий центр (может быть нецелым)
        cx = self.center_x
        cy = self.center_y

        # Важно: x сравниваем с cx, y с cy
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        img = np.zeros((IMG_SIZE, IMG_SIZE), float)

        # Белый центр
        img[dist <= self.radius_white] = 1.0

        # Градиентное кольцо
        mask = (dist > self.radius_white) & (dist <= self.radius_outer)
        img[mask] = (self.radius_outer - dist[mask]) / (self.radius_outer - self.radius_white)

        return img

    def step(self, dt):
        """
        Обновляем время и плавно двигаем центр круга,
        после чего пересобираем картинку.
        """
        self.time += dt

        # Плавное смещение центра по синусам
        self.center_x = self.center_x0 + self.center_amp_x * np.sin(self.center_omega_x * self.time)
        self.center_y = self.center_y0 + self.center_amp_y * np.cos(self.center_omega_y * self.time)

        # На всякий случай не даём центру уйти за границы
        # self.center_x = max(self.radius_outer, min(self.img_size - self.radius_outer, self.center_x))
        # self.center_y = max(self.radius_outer, min(self.img_size - self.radius_outer, self.center_y))

        # Перестраиваем картинку с новым центром
        self.img = self._build_image()

    def get_image(self):
        return self.img


# ============================================================
# 2. Класс "Глаза" (без изменений логики, только таймеры)
# ============================================================
class Eyes:
    def __init__(self, world: World, window_size=20, window_step=20,
                 tick_dt=0.05, move_dt=0.05, periph_block=10,
                 fast_win_steps=3, slow_win_steps=9, MAX_HISTORY_LEN=400):
        self.world = world
        self.window_size = window_size
        self.window_step = window_step
        self.tick_dt = tick_dt
        self.move_dt = move_dt
        self.periph_block = periph_block
        self.fast_win_steps = fast_win_steps
        self.slow_win_steps = slow_win_steps
        self.MAX_HISTORY_LEN = MAX_HISTORY_LEN + slow_win_steps - 1  # Гарантируем, что есть место для slow

        self.timer_tick = 0.0
        self.timer_move = 0.0

        self.positions = self._build_positions()
        self.current_pos_idx = 0

        self.raw_values = []
        self.fast_values = []
        self.slow_values = []
        self.periph_raw_values = []
        self.periph_fast_values = []
        # Предыдущая карта периферии для вычисления движения (motion energy)
        self.prev_periphery_coarse = None

    def _build_positions(self):
        img_size = self.world.img_size
        positions = []
        for top in range(0, img_size - self.window_size + 1, self.window_step):
            for left in range(0, img_size - self.window_size + 1, self.window_step):
                positions.append((top, left))
        return positions

    @staticmethod
    def fovea_response(patch):
        return float(patch.mean())

    def periphery_map(self, big_img):
        h, w = big_img.shape
        block = self.periph_block
        h2 = (h // block) * block
        w2 = (w // block) * block
        if h2 == 0 or w2 == 0: return big_img
        cropped = big_img[:h2, :w2]
        coarse = cropped.reshape(h2 // block, block, w2 // block, block).mean(axis=(1, 3))
        return coarse

    def step(self, dt):
        img = self.world.get_image()
        self.timer_tick += dt
        self.timer_move += dt
        is_tick = False
        is_step = False

        # карта периферии для вывода (здесь будет карта движения)
        periphery_coarse_out = None

        if self.timer_tick >= self.tick_dt:
            is_tick = True
            self.timer_tick -= self.tick_dt
            top, left = self.positions[self.current_pos_idx]
            patch = img[top:top + self.window_size, left:left + self.window_size]

            # Сигналы
            raw = self.fovea_response(patch)
            self.raw_values.append(raw)

            # Ограничение
            if len(self.raw_values) > self.MAX_HISTORY_LEN:
                self.raw_values.pop(0)  # Удаляем самый старый элемент (первый)

            # Сигналы ФОВЕА
            self.fast_values.append(np.mean(self.raw_values[-self.fast_win_steps:]))
            self.slow_values.append(np.mean(self.raw_values[-self.slow_win_steps:]))

            # Ограничение для fast и slow
            if len(self.fast_values) > self.MAX_HISTORY_LEN:
                self.fast_values.pop(0)
            if len(self.slow_values) > self.MAX_HISTORY_LEN:
                self.slow_values.pop(0)

            # -------- ПЕРИФЕРИЯ: motion energy --------
            # Текущая карта периферии (усреднение по блокам)
            periphery_coarse = self.periphery_map(img)

            if (
                    self.prev_periphery_coarse is None
                    or self.prev_periphery_coarse.shape != periphery_coarse.shape
            ):
                # Первый кадр или изменилась форма — считаем, что движения пока нет
                motion_map = np.zeros_like(periphery_coarse)
            else:
                # Разница яркостей между текущим и прошлым кадром
                diff = periphery_coarse - self.prev_periphery_coarse
                diff_abs = np.abs(diff)

                # Маленький порог, чтобы отсечь численный шум
                eps = 1e-6
                motion_map = np.where(diff_abs > eps, diff_abs, 0.0)

            # Обновляем "прошлую" периферию для следующего тика
            self.prev_periphery_coarse = periphery_coarse.copy()

            # Средняя энергия движения: чем больше движется, тем выше сигнал
            per_raw = float(motion_map.mean())
            self.periph_raw_values.append(per_raw)
            if len(self.periph_raw_values) > self.MAX_HISTORY_LEN:
                self.periph_raw_values.pop(0)

            # Быстрый периферийный сигнал теперь основан только на движении
            self.periph_fast_values.append(
                np.mean(self.periph_raw_values[-self.fast_win_steps:])
            )
            if len(self.periph_fast_values) > self.MAX_HISTORY_LEN:
                self.periph_fast_values.pop(0)

            # Для визуализации показываем карту движения
            periphery_coarse_out = motion_map

        if self.timer_move >= self.move_dt:
            is_step = True
            self.timer_move = 0
            if self.current_pos_idx < len(self.positions) - 1:
                self.current_pos_idx += 1

        top, left = self.positions[self.current_pos_idx]

        # Ссылки на списки всегда актуальны
        signals_for_plot = {
            "fovea_raw": self.raw_values,
            "fovea_fast": self.fast_values,
            "fovea_slow": self.slow_values,
            "periphery_fast": self.periph_fast_values
        }

        return {
            "top": top,
            "left": left,
            "is_tick": is_tick,
            "is_step": is_step,
            "periphery_coarse": periphery_coarse_out,
            "signals": signals_for_plot
        }


# ============================================================
# 3. Класс графиков
# ============================================================
class SignalPlotter:
    def __init__(self, ax):
        self.ax = ax
        self.lines = {}
        self.ax.set_ylim(-0.1, 1.1)
        self.ax.set_xlabel("тик")
        self.ax.set_ylabel("сигнал")
        self.ax.set_title("Сигналы")

    def _ensure_line(self, name):
        if name in self.lines: return self.lines[name]
        if name == "periphery_fast":
            (line,) = self.ax.plot([], [], linestyle="--", label=name)
        else:
            (line,) = self.ax.plot([], [], label=name)
        self.lines[name] = line
        self.ax.legend(loc='upper right', fontsize='small')
        return line

    def update(self, signals_dict):
        for name, values in signals_dict.items():
            line = self._ensure_line(name)
            current_len = len(values)
            if current_len > 0:
                y_data = values
                x_data = np.arange(current_len)
                line.set_data(x_data, y_data)
                # Устанавливаем xlim от 0 до текущей длины
                self.ax.set_xlim(0, max(current_len, 1))

        return list(self.lines.values())


# ============================================================
# 4. Сборка с ускорением
# ============================================================

WORLD_DT = 0.01
TICK_DT = 0.05
MOVE_DT = 0.05

# !!! ГЛАВНАЯ НАСТРОЙКА СКОРОСТИ !!!
# Сколько раз просчитать мир, прежде чем 1 раз нарисовать.
# 1 = обычная скорость (видим всё)
# 10 = в 10 раз быстрее (видим рывками, но расчет идет честно)
# 100 = супер-быстро (график летит)
STEPS_PER_FRAME = 10

world = World(img_size=200, radius_outer=50, radius_white=20)
eyes = Eyes(world, window_size=20, window_step=10,
            tick_dt=TICK_DT, move_dt=MOVE_DT, periph_block=10,
            fast_win_steps=3, slow_win_steps=9)

fig, (ax_world, ax_periph, ax_sig) = plt.subplots(1, 3, figsize=(15, 5))

im_world = ax_world.imshow(world.get_image(), cmap='gray', vmin=0, vmax=1)
ax_world.set_title(f"Мир (x{STEPS_PER_FRAME} speed)")
rect_fovea = Rectangle((0, 0), eyes.window_size, eyes.window_size, ec='red', fc='none')
ax_world.add_patch(rect_fovea)
rect_periph = Rectangle((0, 0), world.img_size, world.img_size, ec='cyan', fc='none')
ax_world.add_patch(rect_periph)

init_periph = np.zeros((world.img_size // eyes.periph_block, world.img_size // eyes.periph_block))
im_periph = ax_periph.imshow(init_periph, cmap='gray', vmin=0, vmax=1)
ax_periph.set_title("Периферия")

plotter = SignalPlotter(ax_sig)


def update(frame_idx):
    # Переменные для хранения результата ПОСЛЕДНЕГО шага из цикла
    last_res = None
    latest_periph_coarse = None

    # --- ЦИКЛ ФИЗИКИ ---
    # Крутим мир N раз, ничего не рисуя
    for _ in range(STEPS_PER_FRAME):
        world.step(WORLD_DT)
        res = eyes.step(WORLD_DT)

        # Запоминаем карту периферии, если она обновилась в этом под-шаге
        if res["periphery_coarse"] is not None:
            latest_periph_coarse = res["periphery_coarse"]

        last_res = res

    # --- ОТРИСОВКА (Один раз) ---
    # Рисуем состояние после цикла
    top = last_res["top"]
    left = last_res["left"]
    signals = last_res["signals"]  # Списки сигналов уже содержат данные за все N шагов

    # Обновляем положение фовеального окна
    rect_fovea.set_xy((left, top))

    # Обновляем картинку мира (движущийся круг)
    current_world_img = world.get_image()
    im_world.set_data(current_world_img)

    # Собираем художников (что именно перерисовывать)
    artists = [rect_fovea, rect_periph, im_periph]

    # Если за время цикла карта периферии менялась - обновим картинку
    if latest_periph_coarse is not None:
        im_periph.set_data(latest_periph_coarse)

    if signals:
        line_artists = plotter.update(signals)
        artists.extend(line_artists)

    return artists


ani = FuncAnimation(fig, update, interval=1, blit=False, cache_frame_data=False)
plt.tight_layout()
plt.show()