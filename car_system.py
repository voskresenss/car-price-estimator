import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = 'price_rub'
CAT = ['brand', 'model', 'body_type', 'fuel', 'transmission']
NUM = ['year', 'mileage_km', 'engine_volume_l', 'engine_power_hp', 'owners']
FEATURES = CAT + NUM
NAMES = {'brand': 'Марка', 'model': 'Модель', 'body_type': 'Кузов', 'fuel': 'Топливо',
         'transmission': 'Коробка передач', 'year': 'Год выпуска', 'mileage_km': 'Пробег, км',
         'engine_volume_l': 'Объём двигателя, л', 'engine_power_hp': 'Мощность, л.с.',
         'owners': 'Число владельцев'}
LIMITS = {'year': (1990, 2026), 'mileage_km': (0, 2_000_000), 'engine_volume_l': (0.6, 8.0),
          'engine_power_hp': (30, 800), 'owners': (1, 15)}


def load_data(path='data/cars.csv'):
    raw = pd.read_csv(path, encoding='utf-8-sig')
    return raw, raw.drop_duplicates().reset_index(drop=True)


def split_data(df):
    """Разбиение 60/20/20 со стратификацией по квартилям цены."""
    bins = pd.qcut(df[TARGET], 4, labels=False)
    dev, test = train_test_split(df, test_size=0.20, stratify=bins, random_state=SEED)
    train, val = train_test_split(dev, test_size=0.25, stratify=bins[dev.index], random_state=SEED)
    return train, val, test


def make_model(estimator, log_target=False, cat=CAT, num=NUM):
    """Пайплайн: все обучаемые преобразования выполняются только на обучающей части."""
    prep = ColumnTransformer([
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat),
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')),
                          ('sc', StandardScaler())]), num)])
    pipe = Pipeline([('prep', prep), ('model', estimator)])
    if log_target:
        return TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp)
    return pipe


def metrics(y, p):
    return {'MAE': mean_absolute_error(y, p), 'RMSE': float(np.sqrt(mean_squared_error(y, p))),
            'R2': r2_score(y, p), 'MAPE': float(np.mean(np.abs(p - y) / y) * 100)}


def business_cost(y, p, over=2.0, under=1.0):
    """Средняя стоимость ошибки: переоценка дороже недооценки."""
    d = np.asarray(p) - np.asarray(y)
    return float(np.mean(np.where(d > 0, over * d, -under * d)))


def validate(values, catalog):
    """Проверяет ввод пользователя и возвращает (строка DataFrame, предупреждения)."""
    row, errors, warnings = {}, [], []
    for col in CAT:
        v = values.get(col)
        v = '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        if len(v) > 50:
            errors.append(f'{NAMES[col]}: слишком длинный текст')
        elif not v:
            if col == 'transmission':
                row[col] = np.nan
                warnings.append(f'{NAMES[col]}: не указано, подставлено самое частое значение')
            else:
                errors.append(f'{NAMES[col]}: поле обязательно')
        else:
            row[col] = v
            if v not in catalog[col]:
                warnings.append(f'{NAMES[col]}: значения «{v}» нет в обучающих данных, точность снижена')
    for col in NUM:
        v = values.get(col)
        low, high = LIMITS[col]
        if v is None or str(v).strip() == '' or str(v).strip().lower() == 'nan':
            if col == 'year':
                errors.append(f'{NAMES[col]}: поле обязательно')
            else:
                row[col] = np.nan
                warnings.append(f'{NAMES[col]}: не указано, подставлена медиана')
            continue
        try:
            x = float(str(v).replace(' ', '').replace(',', '.'))
        except ValueError:
            errors.append(f'{NAMES[col]}: введите число')
            continue
        if not np.isfinite(x) or not low <= x <= high:
            errors.append(f'{NAMES[col]}: допустимо от {low} до {high}')
        else:
            row[col] = x
            a, b = catalog['ranges'][col]
            if not a <= x <= b:
                warnings.append(f'{NAMES[col]}: вне диапазона обучающих данных ({a:g}–{b:g})')
    pair = (row.get('brand'), row.get('model'))
    if not errors and pair[0] in catalog['brand'] and pair[1] in catalog['model'] \
            and pair[1] not in catalog['models_of'][pair[0]]:
        errors.append(f'Модель «{pair[1]}» не относится к марке «{pair[0]}»')
    if errors:
        raise ValueError('; '.join(errors))
    return pd.DataFrame([row])[FEATURES], warnings


def make_catalog(df):
    cat = {c: sorted(df[c].dropna().unique().tolist()) for c in CAT}
    cat['models_of'] = {b: sorted(g['model'].unique().tolist()) for b, g in df.groupby('brand')}
    cat['ranges'] = {c: (float(df[c].min()), float(df[c].max())) for c in NUM}
    return cat


class PriceEstimator:
    """Оценка цены автомобиля с диапазоном и объяснением."""

    def __init__(self, bundle):
        self.model = bundle['model']
        self.catalog = bundle['catalog']
        self.low, self.high = bundle['interval']
        self.buyout = bundle['buyout_factor']
        self.background = bundle['background']
        self._explainer = None

    def shap_values(self, X):
        """Вклады исходных признаков в логарифм цены (столбцы one-hot суммируются)."""
        import shap
        pipe = self.model.regressor_
        prep, linear = pipe.named_steps['prep'], pipe.named_steps['model']
        if self._explainer is None:
            back = prep.transform(self.background)
            masker = shap.maskers.Independent(back, max_samples=len(back))
            self._explainer = shap.LinearExplainer(linear, masker)
        values = self._explainer.shap_values(prep.transform(X))
        names = prep.get_feature_names_out()
        out = {}
        for f in FEATURES:
            idx = [i for i, n in enumerate(names)
                   if n == f'num__{f}' or (f in CAT and n.startswith(f'cat__{f}_'))]
            out[f] = values[:, idx].sum(axis=1)
        return pd.DataFrame(out, index=X.index)

    def predict(self, values, asking_price=None):
        X, warnings = validate(values, self.catalog)
        price = float(self.model.predict(X)[0])
        result = {'price': price, 'low': price * self.low, 'high': price * self.high,
                  'buyout': price * self.buyout, 'warnings': warnings, 'verdict': None}
        if asking_price not in (None, ''):
            try:
                ask = float(str(asking_price).replace(' ', '').replace(',', '.'))
            except ValueError:
                raise ValueError('Цена продавца: введите число')
            if not np.isfinite(ask) or ask <= 0:
                raise ValueError('Цена продавца: должна быть положительным числом')
            result['verdict'] = ('ниже рыночного диапазона' if ask < result['low'] else
                                 'выше рыночного диапазона' if ask > result['high'] else
                                 'в пределах рыночного диапазона')
        sv = self.shap_values(X).iloc[0]
        top = sv.abs().sort_values(ascending=False).head(5).index
        result['factors'] = [(NAMES[f], X.iloc[0][f], float((np.exp(sv[f]) - 1) * 100)) for f in top]
        return result
