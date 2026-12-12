import sys
import joblib
import numpy as np
from car_system import PriceEstimator

BASE = dict(brand='Toyota', model='Camry', body_type='Седан', fuel='Бензин', transmission='Автомат',
            year=2018, mileage_km=80000, engine_volume_l=2.5, engine_power_hp=181, owners=2)


def car(**changes):
    return {**BASE, **changes}


# (тип, описание, ввод, ожидание: 'ok' - прогноз, 'warn' - прогноз с предупреждением, 'error' - отказ)
SCENARIOS = [
    ('обычный', 'Toyota Camry 2018, 80 000 км', car(), 'ok'),
    ('обычный', 'Lada Granta 2017, механика', car(brand='Lada', model='Granta', transmission='Механика',
                                                  year=2017, engine_volume_l=1.6, engine_power_hp=90), 'ok'),
    ('обычный', 'BMW X5 2020, дизель', car(brand='BMW', model='X5', body_type='Внедорожник', fuel='Дизель',
                                           year=2020, engine_volume_l=3.0, engine_power_hp=249), 'ok'),
    ('обычный', 'Kia Rio 2016, объём «1,6»', car(brand='Kia', model='Rio', year=2016,
                                                 engine_volume_l='1,6', engine_power_hp=123), 'ok'),
    ('обычный', 'Пробег «45 000» с пробелом', car(mileage_km='45 000'), 'ok'),
    ('сложный', 'Пробег 1 150 000 км', car(mileage_km=1_150_000), 'warn'),
    ('сложный', 'Марка вне обучения: Audi A6', car(brand='Audi', model='A6'), 'warn'),
    ('сложный', 'Пропуски: коробка, мощность, владельцы', car(transmission='', engine_power_hp=np.nan,
                                                              owners=None), 'warn'),
    ('некорректный', 'Пустая форма', {}, 'error'),
    ('некорректный', 'Пробег «много», год 3000', car(mileage_km='много', year=3000), 'error'),
]

EXPECT = {'ok': 'прогноз', 'warn': 'прогноз и предупреждение', 'error': 'сообщение об ошибке'}


def run(estimator):
    rows = []
    for i, (kind, text, values, expected) in enumerate(SCENARIOS, 1):
        try:
            r = estimator.predict(values)
            assert np.isfinite(r['price']) and r['price'] > 0 and r['low'] < r['high']
            got = 'warn' if r['warnings'] else 'ok'
            result = f"{r['price']:,.0f} руб.".replace(',', ' ')
            if r['warnings']:
                result += f", предупреждений: {len(r['warnings'])}"
        except ValueError as e:
            got, result = 'error', str(e)
        status = 'ПРОЙДЕН' if got == expected else 'ПРОВАЛЕН'
        rows.append({'№': i, 'Тип': kind, 'Вход': text, 'Ожидание': EXPECT[expected],
                     'Результат': result, 'Статус': status})
    return rows


if __name__ == '__main__':
    rows = run(PriceEstimator(joblib.load('models/car_price_model.joblib')))
    for r in rows:
        print(f"{r['№']:>2} | {r['Тип']:<12} | {r['Вход']:<40} | {r['Статус']}")
        print(f"     {r['Результат']}")
    passed = sum(r['Статус'] == 'ПРОЙДЕН' for r in rows)
    print(f'Пройдено тестов: {passed} из {len(rows)}')
    sys.exit(passed != len(rows))
