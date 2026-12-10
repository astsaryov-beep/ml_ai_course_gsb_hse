# Данные Olist

При первом запуске ноутбука `common.ensure_data()` скачивает неизменённый CSV, проверяет SHA-256 содержимого и сохраняет локальный gzip `olist_final.csv.gz`. Последующие запуски используют локальный файл. Интернет нужен только для первой загрузки; при отсутствии интернета можно положить исходный gzip из рабочего ZIP в эту папку.

Источник: [Olist Late Delivery, зафиксированный CSV](https://github.com/JustJay7/olist-late-delivery/blob/7f2445cf7d6a37a5fad07a5b4d252ec49b0cb805/data/processed/olist_final.csv). Git blob SHA-1: `19b38434d5ef3cb45853fca22c942995134050d6`. SHA-256 распакованного CSV: `10a47b831dc867b278035e6c85fa9dddf63ec6e0d8efb8516ed2faac6597aee0`. Git blob локального CSV совпал с исходным. Сборка из сырых таблиц не повторялась.

Атрибуция: Olist, [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/. [Лицензия данных референса](https://github.com/JustJay7/olist-late-delivery/blob/main/DATA_LICENSE.md). Сохраняйте атрибуцию и условия лицензии.
