# АвтоОценка: стоимость автомобиля с пробегом

## Запуск (Python 3.13)
    pip install -r requirements.txt
    python app.py                      # интерфейс: http://127.0.0.1:7860
    python tests.py                    # 10 тестовых сценариев

Блокнот `LR18_car_price.ipynb` выполняет весь проект (задания 1-13): открыть и выбрать Run all.

## Google Colab
    !unzip LR18_проект.zip -d project
    %cd project
    !pip install -r requirements.txt
После установки перезапустить среду, открыть блокнот из папки проекта и выполнить все ячейки.
Если блокнот открыт отдельно от папки, первой ячейкой выполнить `%cd /content/project`.

## Состав
- car_system.py: проверка ввода, предобработка, прогноз, объяснение
- app.py: интерфейс Gradio
- tests.py: тестовые сценарии
- data/, models/, figures/, screens/, results/
