import joblib
import gradio as gr
from car_system import PriceEstimator, NAMES

estimator = PriceEstimator(joblib.load('models/car_price_model.joblib'))
catalog = estimator.catalog


def money(x):
    return f'{x:,.0f}'.replace(',', ' ') + ' руб.'


def check(brand, model, body, fuel, gear, year, mileage, volume, power, owners, asking):
    values = dict(brand=brand, model=model, body_type=body, fuel=fuel, transmission=gear, year=year,
                  mileage_km=mileage, engine_volume_l=volume, engine_power_hp=power, owners=owners)
    try:
        r = estimator.predict(values, asking)
    except ValueError as e:
        return '### Ошибка ввода\n' + '\n'.join(f'- {x}' for x in str(e).split('; '))
    except Exception:
        return '### Не удалось выполнить расчёт\nПроверьте введённые значения.'
    blocks = [f"## Оценка: {money(r['price'])}",
              f"Диапазон (80 %): {money(r['low'])} — {money(r['high'])}",
              f"Рекомендуемая цена выкупа: {money(r['buyout'])}"]
    if r['verdict']:
        blocks.append(f"**Цена продавца {r['verdict']}**")
    table = ['| Признак | Значение | Влияние на цену |', '|---|---|---|']
    for name, value, pct in r['factors']:
        value = 'не указано' if value != value else (f'{value:g}' if isinstance(value, float) else value)
        table.append(f'| {name} | {value} | {pct:+.1f} % |')
    blocks += ['### Пять главных факторов', '\n'.join(table)]
    if r['warnings']:
        blocks.append('### Предупреждения\n' + '\n'.join(f'- {w}' for w in r['warnings']))
    return '\n\n'.join(blocks)


def models_for(brand):
    items = catalog['models_of'].get(brand, catalog['model'])
    return gr.update(choices=items, value=items[0])


def pick(col, value):
    return gr.Dropdown(catalog[col], value=value, label=NAMES[col], allow_custom_value=True)


with gr.Blocks(title='АвтоОценка') as demo:
    gr.Markdown('# АвтоОценка: стоимость автомобиля с пробегом')
    with gr.Row():
        with gr.Column():
            with gr.Row():
                brand, model = pick('brand', 'Toyota'), pick('model', 'Camry')
            with gr.Row():
                body, fuel, gear = pick('body_type', 'Седан'), pick('fuel', 'Бензин'), pick('transmission', 'Автомат')
            with gr.Row():
                year = gr.Textbox('2018', label=NAMES['year'])
                mileage = gr.Textbox('80000', label=NAMES['mileage_km'])
                owners = gr.Textbox('2', label=NAMES['owners'])
            with gr.Row():
                volume = gr.Textbox('2.5', label=NAMES['engine_volume_l'])
                power = gr.Textbox('181', label=NAMES['engine_power_hp'])
                asking = gr.Textbox('', label='Цена продавца, руб. (необязательно)')
            button = gr.Button('Проверить', variant='primary')
        with gr.Column():
            output = gr.Markdown('Заполните поля и нажмите «Проверить».')
    brand.input(models_for, brand, model)
    button.click(check, [brand, model, body, fuel, gear, year, mileage, volume, power, owners, asking], output)

if __name__ == '__main__':
    demo.launch()
