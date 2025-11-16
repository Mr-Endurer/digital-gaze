# circle_scan_nn.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

import torch
from torch import optim, nn

from controller_net import ControllerNet, ACTION_TO_IDX, IDX_TO_ACTION

# --------------------------
# 1. Параметры мира и "зрения"
# --------------------------
IMG_SIZE = 300
RADIUS = 50
WINDOW_SIZE = 20
STEP_PIXELS = WINDOW_SIZE  # шаг движения окна = размер окна
CENTER = IMG_SIZE // 2

RECEPTOR_SIZE = 2   # 2x2 пикселя = 1 "колбочка"

FAST_WIN_STEPS = 3  # быстрый уровень: 3 шага
SLOW_WIN_STEPS = 9  # медленный уровень: 9 шагов

FRAME_INTERVAL_MS = 200  # интервал между кадрами анимации, мс

DEVICE = "cuda"      # при желании поставить "cuda"


def animate_optimal_path(img, path_centers, frame_interval_ms=FRAME_INTERVAL_MS):
    """
    Показывает, как окно 20x20 проходит оптимальный путь по контуру круга,
    БЕЗ нейросети, просто по заранее посчитанным шагам.
    """
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))

    ax.set_title("Оптимальный путь окна по контуру")
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])

    rect = Rectangle((0, 0), WINDOW_SIZE, WINDOW_SIZE,
                     edgecolor="lime", facecolor="none", linewidth=2)
    ax.add_patch(rect)

    def update(frame_idx):
        if frame_idx >= len(path_centers):
            return (rect,)

        cx, cy = path_centers[frame_idx]
        top, left = center_to_topleft(cx, cy)
        rect.set_xy((left, top))
        return (rect,)

    ani = FuncAnimation(
        fig, update,
        frames=len(path_centers),
        interval=frame_interval_ms,  # тут как раз 200 мс
        blit=False,
        repeat=False
    )

    plt.tight_layout()
    plt.show()


# --------------------------
# 2. Мир: картинка с кругом
# --------------------------
def create_world():
    y, x = np.ogrid[:IMG_SIZE, :IMG_SIZE]
    circle_mask = (x - CENTER) ** 2 + (y - CENTER) ** 2 <= RADIUS ** 2
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=float)
    img[circle_mask] = 1.0  # белый круг
    return img


# --------------------------
# 3. "Колбочки": усреднение в блоках 2x2
# --------------------------
def photoreceptor_response(patch, receptor_size=RECEPTOR_SIZE):
    h, w = patch.shape
    h2 = (h // receptor_size) * receptor_size
    w2 = (w // receptor_size) * receptor_size

    # если вообще нечего усреднять (окно вылезло за границы) – вернём 0
    if h2 == 0 or w2 == 0:
        return 0.0

    patch = patch[:h2, :w2]

    patch_reshaped = patch.reshape(
        h2 // receptor_size, receptor_size,
        w2 // receptor_size, receptor_size
    )
    receptors = patch_reshaped.mean(axis=(1, 3))
    return receptors.mean()  # один скаляр — средняя яркость по всем "колбочкам"


def snap_to_grid(val, step, offset):
    """
    Загоняет координату val на сетку offset + k*step.
    Например, offset=WINDOW_SIZE//2 (10), step=20 → точки 10, 30, 50, ...
    """
    k = round((val - offset) / step)
    return int(offset + k * step)


def center_to_topleft(cx, cy):
    left = cx - WINDOW_SIZE // 2
    top = cy - WINDOW_SIZE // 2
    return top, left


# --------------------------
# 4. Строим дискретный контур круга и путь по нему
# --------------------------
def build_circle_centers(radius=RADIUS, center=CENTER, n_points=720):
    """
    Строим набор непрерывных точек на окружности и дискретизуем в целые пиксели.
    n_points побольше, чтобы соседние точки отличались не больше, чем на 1 пиксель.
    """
    cx = cy = center
    coords = []
    for k in range(n_points):
        theta = 2.0 * np.pi * k / n_points
        x = int(round(cx + radius * np.cos(theta)))
        y = int(round(cy + radius * np.sin(theta)))
        coords.append((x, y))

    # убираем подряд идущие дубликаты
    unique = [coords[0]]
    for c in coords[1:]:
        if c != unique[-1]:
            unique.append(c)
    return unique


def build_circle_centers_grid(
    radius=RADIUS,
    center=CENTER,
    n_points=720,
    step_pixels=STEP_PIXELS
):
    """
    Строим точки на окружности, а затем проецируем их на сетку
    с шагом step_pixels (20 px), чтобы центры окна ходили по клеткам 20×20.
    """

    cx = cy = center
    coords = []

    # допустимый диапазон центров, чтобы окно не вылезало
    min_c = WINDOW_SIZE // 2
    max_c = IMG_SIZE - WINDOW_SIZE // 2 - 1

    for k in range(n_points):
        theta = 2.0 * np.pi * k / n_points
        x_f = cx + radius * np.cos(theta)
        y_f = cy + radius * np.sin(theta)

        # загоняем на сетку
        x = snap_to_grid(x_f, step_pixels, min_c)
        y = snap_to_grid(y_f, step_pixels, min_c)

        # и подрезаем по границам
        x = max(min_c, min(max_c, x))
        y = max(min_c, min(max_c, y))

        coords.append((x, y))

    # убираем подряд идущие дубликаты
    unique = [coords[0]]
    for c in coords[1:]:
        if c != unique[-1]:
            unique.append(c)

    return unique


def build_axis_path(centers, step_pixels=STEP_PIXELS):
    """
    Из дискретных центров по сетке (шаг 20 px)
    делаем путь с шагами L/R/U/D, где каждый шаг = step_pixels.
    """
    path = [centers[0]]
    actions = []

    for (x2, y2), (x1, y1) in zip(centers[1:], centers[:-1]):
        dx = x2 - x1
        dy = y2 - y1

        # сколько шагов по сетке надо сделать по X и Y
        if step_pixels == 0:
            raise ValueError("step_pixels must be > 0")

        steps_x = int(dx / step_pixels) if dx != 0 else 0
        steps_y = int(dy / step_pixels) if dy != 0 else 0

        # сначала по X
        step_x = step_pixels if steps_x > 0 else -step_pixels
        for _ in range(abs(steps_x)):
            x_prev, y_prev = path[-1]
            x_new = x_prev + step_x
            y_new = y_prev
            path.append((x_new, y_new))
            actions.append("right" if step_x > 0 else "left")

        # затем по Y
        step_y = step_pixels if steps_y > 0 else -step_pixels
        for _ in range(abs(steps_y)):
            x_prev, y_prev = path[-1]
            x_new = x_prev
            y_new = y_prev + step_y
            path.append((x_new, y_new))
            actions.append("down" if step_y > 0 else "up")

    return path, actions


def compute_optimal_path():
    # сначала строим центры по сетке 20×20
    centers = build_circle_centers_grid()
    axis_path, actions = build_axis_path(centers, step_pixels=STEP_PIXELS)
    print(f"[INFO] Оптимальный дискретный путь по контуру круга (сеткой {STEP_PIXELS} px): {len(actions)} шагов")
    return axis_path, actions


# --------------------------
# 5. Формируем обучающую выборку
# --------------------------
def build_training_data(img, path_centers, actions):
    """
    Для каждого шага:
      - берём текущее положение окна,
      - считаем raw сигнал,
      - считаем медленный сигнал (скользящее среднее за SLOW_WIN_STEPS),
      - вход X: медленный сигнал,
      - целевая метка y: действие (0..3).
    """
    raw_vals = []
    slow_vals = []
    labels = []

    for (cx, cy), action in zip(path_centers[:-1], actions):
        top, left = center_to_topleft(cx, cy)
        patch = img[top:top + WINDOW_SIZE, left:left + WINDOW_SIZE]
        raw = photoreceptor_response(patch)
        raw_vals.append(raw)

        # медленный уровень — среднее по последним SLOW_WIN_STEPS raw
        start_slow = max(0, len(raw_vals) - SLOW_WIN_STEPS)
        slow = float(np.mean(raw_vals[start_slow:]))
        slow_vals.append(slow)

        labels.append(ACTION_TO_IDX[action])

    X = np.array(slow_vals, dtype=np.float32).reshape(-1, 1)  # (T, 1)
    y = np.array(labels, dtype=np.int64)                      # (T,)
    return X, y


# --------------------------
# 6. Обучение сети
# --------------------------
def train_controller(X, y, epochs=500, lr=1e-2):
    model = ControllerNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_t)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == 1:
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                acc = (preds == y_t).float().mean().item()
            print(f"[EPOCH {epoch:3d}] loss={loss.item():.4f}, acc={acc*100:.1f}%")

    return model


# --------------------------
# 7. Анимация движения под управлением сети
# --------------------------
def simulate_with_model(img, model, steps, start_center):
    """
    Запускаем окно под управлением сети:
      - считаем raw/fast/slow сигналы,
      - подаём slow в сеть,
      - сеть выбирает действие, окно двигается.
    Возвращаем историю:
      centers, raw_vals, fast_vals, slow_vals
    """
    cx, cy = start_center
    centers = [(cx, cy)]
    raw_vals = []
    fast_vals = []
    slow_vals = []

    for t in range(steps):
        top, left = center_to_topleft(cx, cy)
        patch = img[top:top + WINDOW_SIZE, left:left + WINDOW_SIZE]

        raw = photoreceptor_response(patch)
        raw_vals.append(raw)

        # быстрый уровень
        start_fast = max(0, len(raw_vals) - FAST_WIN_STEPS)
        fast = float(np.mean(raw_vals[start_fast:]))
        fast_vals.append(fast)

        # медленный уровень
        start_slow = max(0, len(raw_vals) - SLOW_WIN_STEPS)
        slow = float(np.mean(raw_vals[start_slow:]))
        slow_vals.append(slow)

        # сеть: вход (1,1) -> выход (1,4)
        with torch.no_grad():
            inp = torch.tensor([[slow]], dtype=torch.float32, device=DEVICE)
            logits = model(inp)
            action_idx = int(torch.argmax(logits, dim=1).item())
            action = IDX_TO_ACTION[action_idx]

        # преобразуем действие в смещение центра (шаг 1 пиксель)
        if action == "left":
            cx -= STEP_PIXELS
        elif action == "right":
            cx += STEP_PIXELS
        elif action == "up":
            cy -= STEP_PIXELS
        elif action == "down":
            cy += STEP_PIXELS

        # защита от выхода за границы
        cx = max(WINDOW_SIZE // 2, min(IMG_SIZE - WINDOW_SIZE // 2 - 1, cx))
        cy = max(WINDOW_SIZE // 2, min(IMG_SIZE - WINDOW_SIZE // 2 - 1, cy))

        centers.append((cx, cy))

    return centers, raw_vals, fast_vals, slow_vals


def animate_simulation(img, centers, raw_vals, fast_vals, slow_vals):
    fig, (ax_img, ax_sig) = plt.subplots(1, 2, figsize=(10, 5))

    # картинка
    ax_img.set_title("Картинка и окно (под управлением сети)")
    im = ax_img.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax_img.set_xticks([])
    ax_img.set_yticks([])

    rect = Rectangle((0, 0), WINDOW_SIZE, WINDOW_SIZE,
                     edgecolor="red", facecolor="none", linewidth=2)
    ax_img.add_patch(rect)

    # графики сигналов
    ax_sig.set_title("Сигналы: raw / fast / slow")
    ax_sig.set_xlabel("Шаг")
    ax_sig.set_ylabel("Яркость")
    ax_sig.set_ylim(-0.1, 1.1)
    line_raw, = ax_sig.plot([], [], label="raw")
    line_fast, = ax_sig.plot([], [], label="fast (3 шага)")
    line_slow, = ax_sig.plot([], [], label="slow (9 шагов)")
    ax_sig.legend()

    def update(frame_idx):
        # на всякий случай ограничим индекс по доступным данным
        max_idx = len(raw_vals) - 1
        if frame_idx > max_idx:
            frame_idx = max_idx

        cx, cy = centers[frame_idx]
        top, left = center_to_topleft(cx, cy)
        rect.set_xy((left, top))

        xs = np.arange(1, frame_idx + 2)
        line_raw.set_data(xs, raw_vals[:frame_idx + 1])
        line_fast.set_data(xs, fast_vals[:frame_idx + 1])
        line_slow.set_data(xs, slow_vals[:frame_idx + 1])

        ax_sig.set_xlim(0, max(10, frame_idx + 2))
        return line_raw, line_fast, line_slow, rect

    ani = FuncAnimation(
        fig, update,
        frames=len(raw_vals),
        interval=FRAME_INTERVAL_MS,  # полсекунды между шагами для наглядности
        blit=False,
        repeat=False
    )

    plt.tight_layout()
    plt.show()


# --------------------------
# 8. Точка входа
# --------------------------
def main():
    # мир
    img = create_world()

    # оптимальный путь по контуру
    path_centers, actions = compute_optimal_path()
    N_opt = len(actions)
    print(f"[INFO] N_opt = {N_opt} шагов")

    # 1) сначала показываем оптимальные шаги (без нейросети)
    animate_optimal_path(img, path_centers, frame_interval_ms=FRAME_INTERVAL_MS)

    # 2) формируем обучающую выборку
    X, y = build_training_data(img, path_centers, actions)
    print(f"[INFO] Dataset: X.shape={X.shape}, y.shape={y.shape}")

    # 3) обучение сети
    model = train_controller(X, y, epochs=500, lr=1e-2)

    # 4) симуляция под управлением сети (ровно N_opt шагов)
    start_center = path_centers[0]
    centers, raw_vals, fast_vals, slow_vals = simulate_with_model(
        img, model, steps=N_opt, start_center=start_center
    )

    # 5) анимация работы сети
    animate_simulation(img, centers, raw_vals, fast_vals, slow_vals)


if __name__ == "__main__":
    main()
