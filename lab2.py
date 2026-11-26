
# -*- coding: utf-8 -*-
import os
import datetime
import cv2
import numpy as np

BASE_DIR    = ""
INPUT_DIR   = os.path.join(BASE_DIR, "data", "input")
OUTPUT_DIR  = os.path.join(BASE_DIR, "data", "output")
LOG_FILE    = os.path.join(BASE_DIR, "logs", "history.txt")
RESULT_PATH = os.path.join(OUTPUT_DIR, "result.jpg")


def write_log(filename, filter_name, status):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] Файл: {filename} | Фильтр: {filter_name} | Статус: {status}\n"
    try:
        with open(LOG_FILE, "a", encoding="UTF-8") as log:
            log.write(line)
    except OSError as e:
        print(f"Не удалось записать в журнал: {e}")


def gaussian_filter(img):
    return cv2.GaussianBlur(img, (5, 5), sigmaX=1.5)


def auto_contrast(img):
    result = np.zeros_like(img)
    for i in range(img.shape[2]):
        ch = img[:, :, i]
        lo = np.percentile(ch, 1)
        hi = np.percentile(ch, 99)
        if hi <= lo:
            result[:, :, i] = ch
            continue
        stretched = (ch.astype(np.float32) - lo) * 255.0 / (hi - lo)
        result[:, :, i] = np.clip(stretched, 0, 255).astype(np.uint8)
    return result


def main():
    filename = input("Введите имя файла (например, image1.jpg): ").strip()
    filepath = os.path.join(INPUT_DIR, filename)
    filter_name = "GaussianBlur + AutoContrast"

    if not os.path.isfile(filepath):
        print("Ошибка: Файл не найден")
        write_log(filename, filter_name, "Ошибка: файл не найден")
        return

    if not os.access(filepath, os.R_OK) or not os.access(filepath, os.W_OK):
        print(f"Ошибка: Нет прав на чтение файла {filename}. Обратитесь к администратору")
        write_log(filename, filter_name, "Ошибка доступа")
        return

    try:
        img = cv2.imread(filepath)
    except PermissionError:
        print(f"Ошибка: Нет прав на чтение файла {filename}. Обратитесь к администратору")
        write_log(filename, filter_name, "Ошибка доступа")
        return
    except (IOError, OSError):
        print("Ошибка: Файл не найден")
        write_log(filename, filter_name, "Ошибка: файл не найден")
        return

    if img is None:
        print("Ошибка: Файл не найден")
        write_log(filename, filter_name, "Ошибка: файл не найден")
        return

    try:
        processed = gaussian_filter(img)
        processed = auto_contrast(processed)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        cv2.imwrite(RESULT_PATH, processed)
        print(f"Готово! Результат сохранён: {RESULT_PATH}")
        write_log(filename, filter_name, "Успешно")
    except Exception as e:
        print(f"Ошибка при обработке: {e}")
        write_log(filename, filter_name, f"Ошибка: {e}")


if __name__ == "__main__":
    main()
