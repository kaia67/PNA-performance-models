import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
import xgboost as xgb
from preprocess import build_windows
os.environ['LOKY_MAX_CPU_COUNT'] = '1'
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
SETTINGS = {
    'RF': {
        'NRE': {
            'forests': [
                {
                    'features': 'process', 'depth': 8, 'leaf': 18,
                    'max_features': 0.7, 'max_samples': 0.8, 'project_weight': 0.5,
                    'use_history': True, 'anchor': None, 'n_estimators': 192,
                    'correction_by_lead': None,
                },
                {
                    'features': 'process', 'depth': 6, 'leaf': 25,
                    'max_features': 0.6, 'max_samples': 0.8, 'project_weight': 0.5,
                    'use_history': True, 'anchor': 'history_median_3', 'n_estimators': 192,
                    'correction_by_lead': [0.7220321501952026, 1.25, 1.1814732941349262],
                },
            ],
            'residual_weight_by_lead': [0.8426398171843641, 1.0, 0.346223433494935],
        },
    },
    'XGBoost': {
        'NRE': {
            'mode': 'history_direct', 'n_estimators': 200, 'learning_rate': 0.025,
            'max_depth': 1, 'min_child_weight': 24, 'reg_lambda': 1.0,
            'reg_alpha': 1.0, 'subsample': 0.7, 'colsample_bytree': 0.85,
            'features': 'all', 'sample_weighting': 'project', 'target_transform': 'identity',
        },
    },
    'LSTM': {
        'name': 'standard',
        'hidden': 128,
        'head_dropout': 0.3,
        'learning_rate': 0.001,
        'robust': False,
        'use_history': False,
        'skip_last': False,
        'epochs': 12,
    },
    'GRU': {
        'name': 'gru_128_mse',
        'hidden': 128,
        'head_dropout': 0.0,
        'learning_rate': 0.001,
        'weight_decay': 0.0001,
        'robust': False,
        'use_history': False,
        'skip_last': False,
        'epochs': 30,
    },
    'Transformer': {
        'name': 'last_step_dropout_0.15',
        'width': 64,
        'heads': 4,
        'layers': 1,
        'dropout': 0.15,
        'weight_decay': 0.0005,
        'time_features': True,
        'use_history': False,
        'readout': 'last_step',
        'epochs': 40,
    },
}
TARGETS = ['E_NH3_N', 'E_NO2_N', 'E_NO3_N', 'NRE']
knn_PROJECT = 'project_id'
knn_SERIES = 'series_id'
knn_REACTOR = 'reactor_id'
knn_MIN_OBSERVED_DAYS = 12
knn_target_cols = ['NRE']
knn_feature_cols = ['R_types', 'S_types', 'Volume', 'Day', 'pH', 'Aeration_ratio', 'DO', 'Aeration_rate', 'HRT', 'Temperature', 'I_COD', 'I_NH3_N', 'I_NO2_N']
knn_CATEGORICAL = ['R_types', 'S_types']
knn_NUMERIC = [name for name in knn_feature_cols if name not in knn_CATEGORICAL]
knn_PROCESS_INPUTS = [name for name in knn_NUMERIC if name not in ('Day', 'Volume', 'Aeration_rate')]

def knn_read_data(path):
    data = pd.read_csv(path, encoding='utf-8-sig', dtype={knn_PROJECT: 'string', knn_REACTOR: 'string'})
    data = data.rename(columns={'Reactor_types': 'R_types', 'Sludge_types': 'S_types'})
    required = [knn_PROJECT, *knn_feature_cols, *knn_target_cols]
    missing = [name for name in required if name not in data.columns]
    if missing or data.columns.duplicated().any():
        raise ValueError
    data[knn_PROJECT] = data[knn_PROJECT].str.strip()
    if data[knn_PROJECT].isna().any() or data[knn_PROJECT].eq('').any():
        raise ValueError
    for name in knn_NUMERIC + knn_target_cols:
        data[name] = pd.to_numeric(data[name], errors='raise').replace([np.inf, -np.inf], np.nan)
    if data[knn_target_cols].isna().any().any():
        raise ValueError
    data.insert(0, 'row_id', np.arange(1, len(data) + 1))
    return data

def knn_assign_series(data):
    data = data.copy()
    if knn_REACTOR in data:
        reactor = data[knn_REACTOR].astype('string').str.strip()
        if reactor.isna().any() or reactor.eq('').any():
            raise ValueError
        data[knn_SERIES] = data[knn_PROJECT] + '/' + reactor
    else:
        data[knn_SERIES] = data[knn_PROJECT]
        p1 = data[knn_PROJECT].eq('P1')
        if p1.any():
            day = data.loc[p1, 'Day']
            reactor = day.diff().lt(0).cumsum() + 1
            if day.isna().any() or reactor.nunique() != 4:
                raise ValueError
            data.loc[p1, knn_SERIES] = 'P1-R' + reactor.astype('string')
    p1 = data[knn_PROJECT].eq('P1')
    if p1.any() and data.loc[p1, knn_SERIES].nunique() != 4:
        raise ValueError
    return data

def knn_time_eligible(data):
    accepted, rejected = ([], [])
    for series, rows in data.groupby(knn_SERIES, sort=False):
        days = rows['Day']
        fixed_categories = all((rows[name].nunique(dropna=True) <= 1 for name in knn_CATEGORICAL))
        if days.notna().all() and days.is_monotonic_increasing and (days.nunique() >= knn_MIN_OBSERVED_DAYS) and fixed_categories:
            accepted.append(series)
        else:
            rejected.append(series)
    selected = data.loc[data[knn_SERIES].isin(accepted)].reset_index(drop=True)
    if selected.empty or (data[knn_PROJECT].eq('P1').any() and selected.loc[selected[knn_PROJECT].eq('P1'), knn_SERIES].nunique() != 4):
        raise ValueError
    return selected

def knn_forward_split(data, start_fraction, end_fraction, *, allow_short=False):
    frame = data.reset_index(drop=True)
    train, test = ([], [])
    for series, rows in frame.groupby(knn_SERIES, sort=False):
        days = np.sort(rows['Day'].unique())
        first = int(len(days) * start_fraction)
        last = int(len(days) * end_fraction)
        if first == 0 or last <= first:
            if allow_short:
                continue
            raise ValueError
        train.extend(rows.index[rows['Day'].lt(days[first])])
        test.extend(rows.index[rows['Day'].between(days[first], days[last - 1])])
    train = np.array(sorted(train), dtype=int)
    test = np.array(sorted(test), dtype=int)
    if allow_short and (not len(test)):
        return (train, test)
    if not len(train) or not len(test) or np.intersect1d(train, test).size:
        raise ValueError
    last_train = frame.iloc[train].groupby(knn_SERIES)['Day'].max()
    first_test = frame.iloc[test].groupby(knn_SERIES)['Day'].min()
    if not first_test.gt(last_train.reindex(first_test.index)).all():
        raise ValueError
    return (train, test)

def knn_features(data):
    return data[[knn_SERIES, *knn_feature_cols]].copy()
rf_SEED = 42
rf_PROJECT = 'project_id'
rf_REACTOR = 'reactor_id'
rf_SERIES = 'reactor_series_id'
rf_TARGETS = ['NRE']
rf_CATEGORICAL = ['R_types', 'S_types']
rf_NUMERIC = ['Volume', 'Day', 'pH', 'Aeration_ratio', 'DO', 'Aeration_rate', 'HRT', 'Temperature', 'I_COD', 'I_NH3_N', 'I_NO2_N']
rf_ENGINEERED = rf_NUMERIC + ['influent_N_load_proxy', 'influent_COD_to_N']
rf_EXTENDED = rf_ENGINEERED + ['influent_N_proxy', 'influent_nitrite_fraction', 'influent_COD_load_proxy']
rf_FEATURE_SETS = {'process': [name for name in rf_EXTENDED if name not in ('Day', 'Volume', 'Aeration_rate')]}
rf_FEATURE_COLUMNS = [*rf_CATEGORICAL, *rf_EXTENDED]
rf_HISTORY_BLOCKS = (0.25, 0.45, 0.65, 0.85, 1.0)
rf_LEAD_CUTOFFS = (7.0, 21.0)
rf_HISTORY_INPUTS = ['pH', 'DO', 'HRT', 'Temperature', 'I_COD', 'I_NH3_N', 'Aeration_rate']
rf_HISTORY_SUMMARIES = ['history_last', 'history_mean_3', 'history_median_3', 'history_mean_7', 'history_std_5', 'history_trend_5']
rf_HISTORY_COLUMNS = [*rf_HISTORY_SUMMARIES, 'history_operating_match', 'days_since_history', *[f'change_since_history_{name}' for name in rf_HISTORY_INPUTS]]

class rf_ForestConfig(NamedTuple):
    features: str
    depth: int | None
    leaf: int
    max_features: float
    max_samples: float | None = None
    project_weight: float = 0.0
    use_history: bool = False
    anchor: str | None = None

class rf_ForestBatch(NamedTuple):
    train_x: pd.DataFrame
    train_y: np.ndarray
    train_groups: np.ndarray
    predict_x: pd.DataFrame

class rf_ForestScore(NamedTuple):
    config: rf_ForestConfig
    correction: np.ndarray | None
    predicted: np.ndarray
    mse: float

class rf_FittedMember(NamedTuple):
    forest: Pipeline
    batch: rf_ForestBatch
    score: rf_ForestScore
    weight: np.ndarray

class rf_FittedForests(NamedTuple):
    members: list[rf_FittedMember]
    local_forests: list[tuple[Pipeline, pd.DataFrame, np.ndarray]]
    local_weight: np.ndarray
    residual_mix: np.ndarray | None
    local_mix: np.ndarray | None

def rf_prepare_features(data, known):
    x = data[rf_CATEGORICAL + rf_NUMERIC].copy()
    incoming = x['I_NH3_N'] + x['I_NO2_N']
    valid_n = incoming.where(incoming.gt(0))
    valid_hrt = x['HRT'].where(x['HRT'].gt(0))
    x['influent_N_proxy'] = valid_n
    x['influent_N_load_proxy'] = valid_n / valid_hrt
    x['influent_COD_to_N'] = x['I_COD'] / valid_n
    x['influent_nitrite_fraction'] = x['I_NO2_N'] / valid_n
    x['influent_COD_load_proxy'] = x['I_COD'] / valid_hrt
    x = x[rf_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    if known:
        x[rf_SERIES] = data[rf_SERIES]
    return x

def rf_read_data(path):
    data = pd.read_csv(path, encoding='utf-8-sig', dtype={rf_PROJECT: 'string', rf_REACTOR: 'string'})
    data[rf_PROJECT] = data[rf_PROJECT].str.strip()
    if data[rf_PROJECT].isna().any() or data[rf_PROJECT].eq('').any():
        raise ValueError
    for column in rf_NUMERIC + rf_TARGETS:
        data[column] = pd.to_numeric(data[column], errors='raise').replace([np.inf, -np.inf], np.nan)
    if data[rf_TARGETS].isna().any().any():
        raise ValueError
    data['row_id'] = np.arange(1, len(data) + 1)
    return data

def rf_time_eligible(data):
    data = data.copy()
    if rf_REACTOR in data:
        reactor = data[rf_REACTOR].astype('string').str.strip()
        if reactor.isna().any() or reactor.eq('').any():
            raise ValueError
        data[rf_SERIES] = data[rf_PROJECT] + '/' + reactor
    else:
        data[rf_SERIES] = data[rf_PROJECT]
        p1 = data[rf_PROJECT].eq('P1')
        if p1.any():
            day = data.loc[p1, 'Day']
            reactor = day.diff().lt(0).cumsum() + 1
            if day.isna().any() or reactor.nunique() != 4:
                raise ValueError
            data.loc[p1, rf_SERIES] = 'P1-R' + reactor.astype('string')
    accepted = []
    rejected = []
    for series, rows in data.groupby(rf_SERIES, sort=False):
        days = rows['Day']
        if days.notna().all() and days.is_monotonic_increasing and (days.nunique() >= 12) and all((rows[column].nunique(dropna=True) <= 1 for column in rf_CATEGORICAL)):
            accepted.append(series)
        else:
            rejected.append(series)
    kept = data.loc[data[rf_SERIES].isin(accepted)].reset_index(drop=True)
    return kept

def rf_forward_split(data, start_fraction, end_fraction, *, allow_empty=False):
    training, testing = ([], [])
    for _, rows in data.groupby(rf_SERIES, sort=False):
        days = np.sort(rows['Day'].unique())
        first = int(len(days) * start_fraction)
        last = int(len(days) * end_fraction)
        if first == 0 or last <= first:
            continue
        candidate_train = rows.index[rows['Day'].lt(days[first])]
        if len(candidate_train) < 2:
            continue
        training.extend(candidate_train)
        testing.extend(rows.index[rows['Day'].between(days[first], days[last - 1])])
    train = np.array(sorted(training), dtype=int)
    test = np.array(sorted(testing), dtype=int)
    if allow_empty and (not len(test)):
        return (train, test)
    if not len(train) or not len(test) or np.intersect1d(train, test).size:
        raise ValueError
    last_train = data.loc[train].groupby(rf_SERIES)['Day'].max()
    first_test = data.loc[test].groupby(rf_SERIES)['Day'].min()
    gap = first_test - last_train.reindex(first_test.index)
    if gap.isna().any() or gap.le(0).any():
        raise ValueError
    return (train, test)

def rf_match_operating_history(days, query):
    reference = days[rf_HISTORY_INPUTS]
    scale = (reference.quantile(0.75) - reference.quantile(0.25)).to_numpy(dtype=float)
    usable = np.isfinite(scale) & (scale > 1e-12)
    if usable.sum() < 2:
        return np.full(len(query), days['observed'].tail(3).mean())
    recent_values = reference.to_numpy(dtype=float)[:, usable]
    incoming = query[rf_HISTORY_INPUTS].to_numpy(dtype=float)[:, usable]
    diff = (incoming[:, None, :] - recent_values[None, :, :]) / scale[usable]
    valid = np.isfinite(diff)
    available = valid.sum(axis=2)
    distance = np.where(valid, np.clip(diff, -10.0, 10.0), 0.0)
    distance = np.square(distance).sum(axis=2) / np.maximum(available, 1)
    distance[available < 2] = np.inf
    nearest = np.argsort(distance, axis=1, kind='stable')[:, :5]
    recent = np.exp((days['Day'].to_numpy() - days['Day'].iat[-1]) / 60.0)
    weights = recent[nearest] / (1.0 + np.take_along_axis(distance, nearest, axis=1))
    supported = weights.sum(axis=1)
    outcomes = days['observed'].to_numpy()[nearest]
    return np.divide((weights * outcomes).sum(axis=1), supported, out=np.full(len(query), days['observed'].tail(3).mean()), where=supported > 0)

def rf_add_history(source_x, source_y, query_x):
    source = source_x[[rf_SERIES, 'Day', *rf_HISTORY_INPUTS]].copy()
    source['observed'] = source_y
    daily = source.groupby([rf_SERIES, 'Day'], as_index=False, sort=True).mean(numeric_only=True)
    summaries = []
    for series, days in daily.groupby(rf_SERIES, sort=False):
        latest = days.iloc[-1]
        values = days['observed']
        recent = days.tail(5)
        span = latest['Day'] - recent['Day'].iat[0]
        summaries.append({rf_SERIES: series, 'source_day': latest['Day'], 'history_last': latest['observed'], 'history_mean_3': values.tail(3).mean(), 'history_median_3': values.tail(3).median(), 'history_mean_7': values.tail(7).mean(), 'history_std_5': recent['observed'].std(ddof=0), 'history_trend_5': (latest['observed'] - recent['observed'].iat[0]) / span if span > 0 else 0.0, **{f'previous_{name}': latest[name] for name in rf_HISTORY_INPUTS}})
    lookup = pd.DataFrame(summaries).set_index(rf_SERIES)
    result = query_x.copy()
    result['days_since_history'] = result['Day'] - result[rf_SERIES].map(lookup['source_day'])
    if result['days_since_history'].isna().any() or result['days_since_history'].le(0).any():
        raise ValueError
    for name in rf_HISTORY_SUMMARIES:
        result[name] = result[rf_SERIES].map(lookup[name])
    for name in rf_HISTORY_INPUTS:
        result[f'change_since_history_{name}'] = result[name] - result[rf_SERIES].map(lookup[f'previous_{name}'])
    source_by_series = dict(list(daily.groupby(rf_SERIES, sort=False)))
    matches = np.empty(len(result), dtype=float)
    for series, positions in result.groupby(rf_SERIES, sort=False).indices.items():
        days = source_by_series[series]
        query = result.iloc[positions]
        matches[positions] = rf_match_operating_history(days, query)
    result['history_operating_match'] = matches
    return result

def rf_make_batches(x, y, groups, split, known):
    train, test = split
    train_x = x.iloc[train].reset_index(drop=True)
    train_y = y[train]
    test_x = x.iloc[test]
    batches = {False: rf_ForestBatch(train_x, train_y, groups[train], test_x)}
    if not known:
        return batches
    history_rows, history_y = ([], [])
    for start, end in zip(rf_HISTORY_BLOCKS, rf_HISTORY_BLOCKS[1:]):
        past, future = rf_forward_split(train_x, start, end, allow_empty=True)
        if len(future):
            history_rows.append(rf_add_history(train_x.iloc[past], train_y[past], train_x.iloc[future]))
            history_y.append(train_y[future])
    if history_rows:
        with_history = pd.concat(history_rows, ignore_index=True)
        test_history = rf_add_history(train_x, train_y, test_x)
        batches[True] = rf_ForestBatch(with_history, np.concatenate(history_y), with_history[rf_SERIES].to_numpy(), test_history)
    return batches

def rf_training_weights(x, groups, config):
    _, indices = np.unique(groups, return_inverse=True)
    weights = np.ones(len(x), dtype=float)
    group_mass = np.bincount(indices, weights=weights)
    weights /= group_mass[indices] ** config.project_weight
    return weights / weights.mean()

def rf_fit_forest(x, y, groups, config, trees):
    numeric = rf_FEATURE_SETS['process'] + rf_HISTORY_COLUMNS
    prep = ColumnTransformer([('numeric', SimpleImputer(strategy='median'), numeric), ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), rf_CATEGORICAL)])
    forest = Pipeline([('prep', prep), ('rf', RandomForestRegressor(n_estimators=trees, max_depth=config.depth, min_samples_leaf=config.leaf, max_features=config.max_features, max_samples=config.max_samples, n_jobs=1, random_state=rf_SEED))])
    weights = rf_training_weights(x, groups, config)
    if config.anchor is not None:
        y = y - x[config.anchor].to_numpy(dtype=float)
    return forest.fit(x, y, rf__sample_weight=weights)

def rf_fit_and_predict_raw(batch, config, trees):
    forest = rf_fit_forest(batch.train_x, batch.train_y, batch.train_groups, config, trees)
    return (forest, forest.predict(batch.predict_x))

def rf_lead_bands(days):
    return np.searchsorted(rf_LEAD_CUTOFFS, days, side='left')

def rf_make_full_nre_bundle(forests, data, x, train, known):
    return {'schema_version': 1, 'known': known, 'lead_cutoffs': rf_LEAD_CUTOFFS, 'global_models': [{'pipeline': member.forest, 'anchor': member.score.config.anchor, 'correction': member.score.correction} for member in forests.members], 'residual_mix': forests.residual_mix, 'history_x': x.iloc[train][[rf_SERIES, 'Day', *rf_HISTORY_INPUTS]].reset_index(drop=True), 'history_y': data.iloc[train].NRE.to_numpy(dtype=float)}

def rf_predict_full_nre(bundle, rows):
    x = rf_prepare_features(rows, True)
    if x.empty:
        return np.empty(0, dtype=float)
    history = rf_add_history(bundle['history_x'], bundle['history_y'], x)
    lead = np.searchsorted(bundle['lead_cutoffs'], history['days_since_history'], side='left')
    residual_weight = bundle['residual_mix'][lead]
    predicted = np.zeros(len(x), dtype=float)
    for member, weight in zip(bundle['global_models'], (1.0 - residual_weight, residual_weight)):
        values = member['pipeline'].predict(history)
        if member['anchor'] is not None:
            values = history[member['anchor']].to_numpy(dtype=float) + member['correction'][lead] * values
        predicted += weight * values
    return predicted

class xgb_Config:
    FEATURE_COLS = ['R_types', 'S_types', 'Volume', 'Day', 'pH', 'Aeration_ratio', 'DO', 'Aeration_rate', 'HRT', 'Temperature', 'I_COD', 'I_NH3_N', 'I_NO2_N']
    TARGET_COLS = ['NRE']
    TARGET_COL = 'NRE'
    NOM_CAT_FEATURES = ['R_types', 'S_types']
    ENCODING = 'utf-8-sig'
    GROUP_COL = 'project_id'
    REACTOR_COL = 'reactor_id'
    MIN_OBSERVED_DAYS = 12
xgb_DERIVED_COLS = ['Tem_pH', 'Log_Day', 'I_NH3_NO2_loading', 'I_COD_per_NH3_NO2']
xgb_PROCESS_DROP_COLS = {'Day', 'Log_Day', 'Volume', 'Aeration_rate'}

def xgb_derive_features(X):
    frame = X.copy()
    frame['Tem_pH'] = frame['Temperature'] * frame['pH']
    frame['Log_Day'] = np.log1p(frame['Day'].where(frame['Day'] >= 0))
    available_n = frame['I_NH3_N'] + frame['I_NO2_N']
    positive_hrt = frame['HRT'].where(frame['HRT'] > 0)
    frame['I_NH3_NO2_loading'] = 24.0 * available_n / positive_hrt
    frame['I_COD_per_NH3_NO2'] = frame['I_COD'] / available_n.where(available_n > 0)
    return frame.replace([np.inf, -np.inf], np.nan)

def xgb_load_data(path):
    raw = pd.read_csv(path, encoding=xgb_Config.ENCODING, dtype={xgb_Config.GROUP_COL: 'string'})
    raw.index = pd.RangeIndex(1, len(raw) + 1, name='row_id')
    required = [xgb_Config.GROUP_COL, *xgb_Config.FEATURE_COLS, *xgb_Config.TARGET_COLS]
    missing = [column for column in required if column not in raw]
    if missing or raw.columns.duplicated().any():
        raise ValueError
    groups = raw[xgb_Config.GROUP_COL].str.strip()
    if groups.isna().any() or groups.eq('').any():
        raise ValueError
    X = raw[xgb_Config.FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    y = raw[xgb_Config.TARGET_COLS].replace([np.inf, -np.inf], np.nan)
    eligible = y.notna().all(axis=1)
    reactors = xgb_identify_reactors(X, groups)
    return (X.loc[eligible], y.loc[eligible], groups.loc[eligible], reactors.loc[eligible])

def xgb_prepare_features(train, validation):
    numeric = [column for column in xgb_Config.FEATURE_COLS if column not in xgb_Config.NOM_CAT_FEATURES]
    categorical_cols = xgb_Config.NOM_CAT_FEATURES.copy()
    if xgb_Config.REACTOR_COL in train.columns:
        categorical_cols.append(xgb_Config.REACTOR_COL)
    categorical = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='__missing__')), ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    encoder = ColumnTransformer([('numeric', 'passthrough', numeric + xgb_DERIVED_COLS), ('categorical', categorical, categorical_cols)], verbose_feature_names_out=False)
    X_train = encoder.fit_transform(xgb_derive_features(train)).astype(np.float32)
    X_val = encoder.transform(xgb_derive_features(validation)).astype(np.float32)
    names = list(encoder.get_feature_names_out())
    no_reactor = np.array([not name.startswith(f'{xgb_Config.REACTOR_COL}_') for name in names], dtype=bool)
    masks = {'all': no_reactor, 'process': no_reactor & np.array([name not in xgb_PROCESS_DROP_COLS for name in names]), 'reactor': np.ones(len(names), dtype=bool)}
    return (X_train, X_val, encoder, masks)

def xgb_project_weights(groups):
    counts = groups.groupby(groups).transform('size').to_numpy(dtype=float)
    weights = 1.0 / counts
    return weights / weights.mean()

def xgb_identify_reactors(X, projects):
    reactors = projects.copy().rename(xgb_Config.REACTOR_COL)
    p1 = X.loc[projects.eq('P1'), 'Day']
    if len(p1):
        if p1.isna().any():
            raise ValueError
        runs = p1.diff().lt(0).cumsum() + 1
        if runs.nunique() != 4:
            raise ValueError
        reactors.loc[p1.index] = 'P1-R' + runs.astype(str)
    return reactors

def xgb_validate_reactor_days(X, reactors):
    data = X.assign(**{xgb_Config.REACTOR_COL: reactors})
    invalid = []
    for reactor, rows in data.groupby(xgb_Config.REACTOR_COL, sort=False):
        days = rows['Day']
        if days.isna().any() or not days.is_monotonic_increasing or days.nunique() < xgb_Config.MIN_OBSERVED_DAYS or any((rows[column].nunique(dropna=True) > 1 for column in xgb_Config.NOM_CAT_FEATURES)):
            invalid.append(reactor)
    if invalid:
        raise ValueError

def xgb_forward_split(X, reactors, start_fraction, end_fraction):
    dates = pd.DataFrame({'Day': X['Day'], xgb_Config.REACTOR_COL: reactors}).reset_index(drop=True)
    train_indices, later_indices = ([], [])
    for reactor, rows in dates.groupby(xgb_Config.REACTOR_COL, sort=False):
        days = np.sort(rows['Day'].unique())
        first = int(len(days) * start_fraction)
        end = int(len(days) * end_fraction)
        if first == 0 or end <= first:
            raise ValueError
        train_indices.extend(rows.index[rows['Day'].lt(days[first])])
        later_indices.extend(rows.index[rows['Day'].between(days[first], days[end - 1])])
    train = np.array(sorted(train_indices), dtype=int)
    later = np.array(sorted(later_indices), dtype=int)
    if not len(train) or not len(later) or np.intersect1d(train, later).size:
        raise ValueError
    train_max = dates.iloc[train].groupby(xgb_Config.REACTOR_COL)['Day'].max()
    later_min = dates.iloc[later].groupby(xgb_Config.REACTOR_COL)['Day'].min()
    if not train_max.index.equals(later_min.index) or not train_max.lt(later_min).all():
        raise ValueError
    return (train, later)
xgb_HISTORY_COLUMNS = ['history_age_days', 'history_observed_days', 'last', 'recent3', 'recent7', 'recent14', 'history_mean', 'history_sd', 'history_trend']

def xgb_frozen_profiles(X, y, reactors):
    labeled = y.assign(Day=X['Day'], reactor_id=reactors)
    profiles = {}
    for reactor, rows in labeled.groupby(xgb_Config.REACTOR_COL, sort=False):
        daily = rows.groupby('Day')[xgb_Config.TARGET_COLS].mean()
        recent = daily.tail(7)
        span = float(recent.index[-1] - recent.index[0])
        trend = (recent.iloc[-1] - recent.iloc[0]) / span if span else recent.iloc[-1] * 0
        profiles[reactor] = pd.DataFrame({'last': daily.iloc[-1], 'recent3': daily.tail(3).mean(), 'recent7': recent.mean(), 'recent14': daily.tail(14).mean(), 'history_mean': daily.mean(), 'history_sd': daily.std(ddof=0), 'history_trend': trend, 'origin_day': daily.index[-1], 'history_observed_days': len(daily)})
    return profiles

def xgb_history_features(profiles, X, reactors):
    features = {target: pd.DataFrame(index=X.index, columns=xgb_HISTORY_COLUMNS, dtype=float) for target in xgb_Config.TARGET_COLS}
    for reactor, indexes in reactors.groupby(reactors, sort=False).groups.items():
        profile = profiles[reactor]
        age = X.loc[indexes, 'Day'] - profile['origin_day'].iloc[0]
        if age.isna().any() or not age.gt(0).all():
            raise ValueError
        for target in xgb_Config.TARGET_COLS:
            frame = features[target]
            frame.loc[indexes, 'history_age_days'] = age
            for column in xgb_HISTORY_COLUMNS[1:]:
                frame.loc[indexes, column] = profile.loc[target, column]
    return features

def xgb_prepare_fold(train, y_train, train_ids, validation, val_ids, *, known):
    if known:
        train = train.assign(reactor_id=train_ids)
        validation = validation.assign(reactor_id=val_ids)
    X_train, X_val, encoder, masks = xgb_prepare_features(train, validation)
    prepared = {'X_train': X_train, 'X_val': X_val, 'encoder': encoder, 'masks': masks, 'weights': xgb_project_weights(train_ids), 'target_rows': y_train, 'profiles': None}
    if known:
        profiles = xgb_frozen_profiles(train, y_train, train_ids)
        val_history = xgb_history_features(profiles, validation, val_ids)
        blocks = {target: [] for target in xgb_Config.TARGET_COLS}
        for start, end in ((0.25, 0.5), (0.5, 0.75), (0.75, 1.0)):
            prefix, future = xgb_forward_split(train, train_ids, start, end)
            old = xgb_frozen_profiles(train.iloc[prefix], y_train.iloc[prefix], train_ids.iloc[prefix])
            history = xgb_history_features(old, train.iloc[future], train_ids.iloc[future])
            for target in xgb_Config.TARGET_COLS:
                blocks[target].append(history[target])
        train_history = {target: pd.concat(parts).sort_index() for target, parts in blocks.items()}
        history_index = train_history[xgb_Config.TARGET_COL].index
        positions = train.index.get_indexer(history_index)
        if history_index.has_duplicates or (positions < 0).any():
            raise ValueError
        prepared.update({'profiles': profiles, 'train_history': train_history, 'val_history': val_history, 'history_positions': positions, 'history_weights': xgb_project_weights(train_ids.loc[history_index])})
    return prepared
seq_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
seq_PROJECT_COL = 'project_id'
seq_WINDOW_SIZE = 5
seq_target_cols = ['E_NH3_N', 'E_NO2_N', 'E_NO3_N', 'NRE']
seq_feature_cols = ['Reactor_types', 'Sludge_types', 'Volume', 'Day', 'pH', 'Aeration_ratio', 'DO', 'Aeration_rate', 'HRT', 'Temperature', 'I_COD', 'I_NH3_N', 'I_NO2_N']
seq_nominal_categorical_features = ['Reactor_types', 'Sludge_types']
seq_numeric_features = [c for c in seq_feature_cols if c not in seq_nominal_categorical_features]
lstm_NUM_LAYERS = 2
lstm_DROPOUT = 0.2
seq_BATCH_SIZE = 64
seq_GAP_DAYS = 2
seq_P1_REACTORS = {f'P1_S{i:03d}': f'P1-R{i}' for i in range(1, 5)}
seq_REACTOR_COL = 'reactor_id'

class lstm_TrainingConfig(NamedTuple):
    name: str
    hidden: int
    head_dropout: float
    learning_rate: float
    robust: bool
    use_history: bool
    skip_last: bool

class seq_Windows(NamedTuple):
    groups: np.ndarray
    reactors: np.ndarray
    row_ids: np.ndarray
    source_rows: np.ndarray
    days: np.ndarray
    targets: np.ndarray
    steps: pd.DataFrame

def seq_read_windows(path, doi_path='data/DATA_doi.xlsx'):
    aliases = {'Reactor_types': 'R_types', 'Sludge_types': 'S_types'}
    columns_by_step = [[f'{aliases.get(feature, feature)}_t{step}' for feature in seq_feature_cols] for step in range(1, seq_WINDOW_SIZE + 1)]
    input_columns = [column for step_columns in columns_by_step for column in step_columns]
    source_columns = [f'source_row_t{step}' for step in range(1, seq_WINDOW_SIZE + 1)]
    day_columns = [f'Day_t{step}' for step in range(1, seq_WINDOW_SIZE + 1)]
    df = build_windows(path, doi_path)
    required_columns = [seq_PROJECT_COL, 'series_id', 'window_size', 'horizon_steps', 'target_source_row', 'target_day', *source_columns, *input_columns, *seq_target_cols]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError
    if not df['window_size'].eq(seq_WINDOW_SIZE).all() or not df['horizon_steps'].eq(0).all():
        raise ValueError
    df = df.replace([np.inf, -np.inf], np.nan)
    complete_targets = df[seq_target_cols].notna().all(axis=1)
    if not complete_targets.all():
        excluded = df.loc[~complete_targets, seq_PROJECT_COL].value_counts().sort_index()
    df = df.loc[complete_targets].reset_index(drop=True)
    groups = df[seq_PROJECT_COL].str.strip()
    if groups.isna().any() or groups.eq('').any():
        raise ValueError
    source_rows = df[source_columns].to_numpy(dtype=float)
    row_ids = df['target_source_row'].to_numpy(dtype=float)
    if not np.isfinite(source_rows).all() or not np.isfinite(row_ids).all():
        raise ValueError
    if (source_rows < 1).any() or not np.equal(source_rows, np.floor(source_rows)).all():
        raise ValueError
    if not np.array_equal(source_rows[:, -1], row_ids) or pd.Index(row_ids).has_duplicates:
        raise ValueError
    source_rows = source_rows.astype(np.int64)
    row_ids = row_ids.astype(np.int64)
    day_values = df[day_columns].to_numpy(dtype=float)
    if not np.isfinite(day_values).all() or not np.all(np.diff(day_values, axis=1) > 0) or (not np.array_equal(day_values[:, -1], df['target_day'].to_numpy(dtype=float))):
        raise ValueError
    p1 = groups.eq('P1')
    reactors = groups.copy()
    if p1.any():
        identified = df.loc[p1, 'series_id'].map(seq_P1_REACTORS)
        if identified.isna().any() or identified.nunique() != len(seq_P1_REACTORS):
            raise ValueError
        reactors.loc[p1] = identified.to_numpy()
    source_groups = pd.DataFrame({'source_row': source_rows.ravel(), seq_REACTOR_COL: np.repeat(reactors.to_numpy(), seq_WINDOW_SIZE)})
    if source_groups.groupby('source_row')[seq_REACTOR_COL].nunique().gt(1).any():
        raise ValueError
    y = df[seq_target_cols].to_numpy(dtype=float)
    step_frames = [df[step_columns].set_axis(seq_feature_cols, axis='columns') for step_columns in columns_by_step]
    step_rows = pd.concat(step_frames, keys=range(seq_WINDOW_SIZE), names=['step', 'window'])
    step_rows = step_rows.reorder_levels(['window', 'step']).sort_index()
    return seq_Windows(groups.to_numpy(dtype=str), reactors.to_numpy(dtype=str), row_ids, source_rows, day_values, y, step_rows)
seq_numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
seq_categorical_transformer = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
seq_preprocessor = ColumnTransformer([('num', seq_numeric_transformer, seq_numeric_features), ('cat', seq_categorical_transformer, seq_nominal_categorical_features)])

class lstm_LSTMModel(nn.Module):

    def __init__(self, input_dim, context_dim, config):
        super().__init__()
        self.skip_last = config.skip_last
        self.norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(input_dim, config.hidden, lstm_NUM_LAYERS, batch_first=True, dropout=lstm_DROPOUT)
        self.dropout = nn.Dropout(config.head_dropout)
        head_dim = config.hidden + context_dim + (input_dim if self.skip_last else 0)
        self.fc1 = nn.Linear(head_dim, config.hidden // 2)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(config.hidden // 2, len(seq_target_cols))

    def forward(self, sequence, context):
        encoded, _ = self.lstm(self.norm(sequence))
        parts = [self.dropout(encoded[:, -1, :]), context]
        if self.skip_last:
            parts.append(sequence[:, -1, :])
        return self.fc2(self.relu(self.fc1(torch.cat(parts, dim=-1))))

def seq_known_indices(data):
    source_dates = pd.DataFrame({seq_REACTOR_COL: np.repeat(data.reactors, seq_WINDOW_SIZE), 'row': data.source_rows.ravel(), 'day': data.days.ravel()}).drop_duplicates()
    if source_dates.duplicated(['row']).any():
        raise ValueError
    source_dates = source_dates.sort_values('row')
    ordered = source_dates.groupby(seq_REACTOR_COL)['day'].apply(lambda values: values.is_monotonic_increasing)
    use = ordered.index[ordered]
    return np.flatnonzero(np.isin(data.reactors, use))

def seq_check_split(data, train, test, protocol):
    if len(train) == 0 or len(test) == 0 or np.intersect1d(train, test).size:
        raise ValueError
    if np.intersect1d(data.source_rows[train], data.source_rows[test]).size:
        raise ValueError
    if protocol == 'strict':
        if set(data.groups[train]) & set(data.groups[test]):
            raise ValueError
        return
    for reactor in np.unique(data.reactors[test]):
        past = train[data.reactors[train] == reactor]
        future = test[data.reactors[test] == reactor]
        if not len(past) or data.days[past, -1].max() > data.days[future, 0].min() - seq_GAP_DAYS:
            raise ValueError

def seq_forward_split(data, indices, start, end, min_days):
    train_parts, test_parts = ([], [])
    for reactor in np.unique(data.reactors[indices]):
        reactor_indices = indices[data.reactors[indices] == reactor]
        target_days = data.days[reactor_indices, -1]
        dates = np.unique(target_days)
        if len(dates) < min_days:
            continue
        first, last = (int(start * len(dates)), int(end * len(dates)))
        if first == 0 or last <= first:
            continue
        future = reactor_indices[np.isin(target_days, dates[first:last])]
        past = reactor_indices[target_days <= data.days[future, 0].min() - seq_GAP_DAYS]
        overlap = np.isin(data.source_rows[past], data.source_rows[future].ravel()).any(axis=1)
        bad_days = data.days[past[overlap], -1]
        past = past[~np.isin(data.days[past, -1], bad_days)]
        if len(past) >= seq_WINDOW_SIZE:
            train_parts.append(past)
            test_parts.append(future)
    if not train_parts:
        raise ValueError
    train = np.sort(np.concatenate(train_parts))
    test = np.sort(np.concatenate(test_parts))
    seq_check_split(data, train, test, 'known')
    return (train, test)

def seq_rows_for_windows(data, indices):
    positions = indices[:, None] * seq_WINDOW_SIZE + np.arange(seq_WINDOW_SIZE)
    return data.steps.iloc[positions.ravel()]

def seq_fit_preprocessor(data, train):
    _, positions = np.unique(data.source_rows[train].ravel(), return_index=True)
    return clone(seq_preprocessor).fit(seq_rows_for_windows(data, train).iloc[np.sort(positions)])

def seq_transform_windows(data, fitted, indices):
    rows = fitted.transform(seq_rows_for_windows(data, indices))
    sequence = rows.reshape(len(indices), seq_WINDOW_SIZE, rows.shape[1])
    days = data.days[indices]
    gap = np.diff(days, prepend=days[:, :1], axis=1)
    return np.concatenate((sequence, gap[:, :, None] / 3.0), axis=2).astype(np.float32)

def seq_predict_sequences(model, sequences, context):
    execution_device = next(model.parameters()).device
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(sequences), seq_BATCH_SIZE):
            batch = torch.as_tensor(sequences[start:start + seq_BATCH_SIZE], device=execution_device)
            ctx = torch.as_tensor(context[start:start + seq_BATCH_SIZE], device=execution_device)
            predictions.append(model(batch, ctx).cpu().numpy())
    return np.concatenate(predictions)

class gru_TrainingConfig(NamedTuple):
    name: str
    hidden: int
    head_dropout: float
    learning_rate: float
    weight_decay: float
    robust: bool
    use_history: bool
    skip_last: bool

class gru_GRUModel(nn.Module):

    def __init__(self, input_dim, context_dim, config):
        super().__init__()
        self.skip_last = config.skip_last
        self.gru = nn.GRU(input_dim, config.hidden, batch_first=True)
        self.dropout = nn.Dropout(config.head_dropout)
        head_dim = config.hidden + context_dim + (input_dim if self.skip_last else 0)
        self.fc = nn.Linear(head_dim, len(seq_target_cols))

    def forward(self, sequence, context):
        encoded, _ = self.gru(sequence)
        parts = [self.dropout(encoded[:, -1, :]), context]
        if self.skip_last:
            parts.append(sequence[:, -1, :])
        return self.fc(torch.cat(parts, dim=-1))

class transformer_TrainingConfig(NamedTuple):
    name: str
    width: int
    heads: int
    layers: int
    dropout: float
    weight_decay: float
    time_features: bool
    use_history: bool
    readout: str = 'last_step'

class transformer_TransformerModel(nn.Module):

    def __init__(self, input_dim, context_dim, config):
        super().__init__()
        self.readout = config.readout
        self.embedding = nn.Linear(input_dim, config.width)
        encoder_layer = nn.TransformerEncoderLayer(d_model=config.width, nhead=config.heads, dim_feedforward=2048, dropout=config.dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.layers)
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(config.width, len(seq_target_cols))

    def forward(self, sequence, context):
        encoded = self.transformer(self.embedding(sequence))
        state = encoded.mean(dim=1) if self.readout == 'mean_pool' else encoded[:, -1, :]
        return self.fc(self.dropout(state))

def train_knn(data_path):
    data = knn_time_eligible(knn_assign_series(knn_read_data(data_path)))
    train, test = knn_forward_split(data, 0.8, 1.0)
    x = knn_features(data)
    names = [*knn_PROCESS_INPUTS, 'Day']
    prep = ColumnTransformer([('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', MinMaxScaler(clip=True))]), names), ('series', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [knn_SERIES])], transformer_weights={'series': float(len(names) + 1)})
    model = KNeighborsRegressor(n_neighbors=2, weights='distance', metric='euclidean')
    model.fit(prep.fit_transform(x.iloc[train]), data.iloc[train].NRE.to_numpy())
    predicted = model.predict(prep.transform(x.iloc[test]))
    return {'models': {'NRE': {'model': model, 'preprocessor': prep}}, 'test_row_ids': data.iloc[test].row_id.to_numpy(), 'test_truth': data.iloc[test].NRE.to_numpy(), 'test_predictions': predicted}

def train_rf(data_path):
    data = rf_time_eligible(rf_read_data(data_path))
    train, test = rf_forward_split(data, 0.8, 1.0)
    x = rf_prepare_features(data, True)
    plan = SETTINGS['RF']['NRE']
    batches = rf_make_batches(x, data.NRE.to_numpy(), data[rf_SERIES].to_numpy(), (train, test), known=True)
    lead = rf_lead_bands(batches[True].predict_x['days_since_history'].to_numpy())
    mix = np.asarray(plan['residual_weight_by_lead'])
    members = []
    predicted = np.zeros(len(test))
    for params, weight in zip(plan['forests'], (1.0 - mix[lead], mix[lead])):
        config = rf_ForestConfig(**{k: v for k, v in params.items() if k in rf_ForestConfig._fields})
        batch = batches[True]
        forest, raw = rf_fit_and_predict_raw(batch, config, params['n_estimators'])
        correction = None if params['correction_by_lead'] is None else np.asarray(params['correction_by_lead'])
        score = rf_ForestScore(config, correction, raw, float('nan'))
        if config.anchor is not None:
            raw = batch.predict_x[config.anchor].to_numpy(dtype=float) + correction[lead] * raw
        predicted += weight * raw
        members.append(rf_FittedMember(forest, batch, score, weight))
    forests = rf_FittedForests(members, [], np.zeros(len(test)), mix, None)
    bundle = rf_make_full_nre_bundle(forests, data, x, train, True)
    return {'data': data, 'train_indices': train, 'test_indices': test, 'forests': {'NRE': forests}, 'bundle': bundle, 'test_row_ids': data.iloc[test].row_id.to_numpy(), 'test_truth': data.iloc[test].NRE.to_numpy(), 'test_predictions': predicted}

def train_xgboost(data_path):
    x, y, projects, reactors = xgb_load_data(data_path)
    xgb_validate_reactor_days(x, reactors)
    train, test = xgb_forward_split(x, reactors, 0.8, 1.0)
    fold = xgb_prepare_fold(x.iloc[train], y.iloc[train], reactors.iloc[train], x.iloc[test], reactors.iloc[test], known=True)
    mask = fold['masks']['all']
    train_x = np.column_stack((fold['X_train'][fold['history_positions']][:, mask], fold['train_history']['NRE'].to_numpy(dtype=np.float32)))
    test_x = np.column_stack((fold['X_val'][:, mask], fold['val_history']['NRE'].to_numpy(dtype=np.float32)))
    params = SETTINGS['XGBoost']['NRE']
    options = {k: v for k, v in params.items() if k not in ('mode', 'anchor', 'correction', 'features', 'sample_weighting', 'target_transform')}
    model = xgb.XGBRegressor(objective='reg:squarederror', tree_method='hist', random_state=42, n_jobs=2, **options)
    model.fit(train_x, y.iloc[train].NRE.to_numpy(dtype=np.float64)[fold['history_positions']], sample_weight=fold['history_weights'])
    predicted = model.predict(test_x).astype(np.float64)
    return {'models': {'NRE': {'model': model, 'parameters': params, 'feature_mask': mask}}, 'encoder': fold['encoder'], 'profiles': fold['profiles'], 'test_row_ids': x.iloc[test].index.to_numpy(), 'test_truth': y.iloc[test].NRE.to_numpy(), 'test_predictions': predicted}

def fit_sequence(name, config, sequences, context, labels, epochs):
    torch.manual_seed(42)
    model_type = {'LSTM': lstm_LSTMModel, 'GRU': gru_GRUModel, 'Transformer': transformer_TransformerModel}[name]
    model = model_type(sequences.shape[-1], context.shape[1], config).to(seq_DEVICE)
    if name == 'LSTM':
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-05)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0.1 * config.learning_rate)
    elif name == 'GRU':
        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80, eta_min=0.1 * config.learning_rate)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=config.weight_decay)
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=10), optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120)], milestones=[10])
    loader = DataLoader(TensorDataset(torch.as_tensor(sequences), torch.as_tensor(context), torch.as_tensor(labels, dtype=torch.float32)), batch_size=64, shuffle=True)
    weights = torch.ones(4, dtype=torch.float32, device=seq_DEVICE)
    for epoch in range(epochs):
        model.train()
        if name == 'Transformer':
            optimizer.zero_grad()
        for batch_idx, (xb, ctx, yb) in enumerate(loader):
            xb, ctx, yb = (xb.to(seq_DEVICE), ctx.to(seq_DEVICE), yb.to(seq_DEVICE))
            if name != 'Transformer':
                optimizer.zero_grad()
            pred = model(xb, ctx)
            if name == 'Transformer':
                loss = 0.6 * nn.HuberLoss(delta=0.4)(pred, yb) + 0.4 * nn.MSELoss()(pred, yb)
                group_start = batch_idx // 2 * 2
                group_size = min(2, len(loader) - group_start)
            else:
                loss = (nn.MSELoss(reduction='none')(pred, yb) * weights).sum(dim=1).mean() / weights.sum()
                group_size = 1
            if not torch.isfinite(loss):
                raise FloatingPointError
            (loss / group_size).backward()
            if name != 'Transformer' or (batch_idx + 1) % 2 == 0 or batch_idx + 1 == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), 0.9 if name == 'Transformer' else 1.0)
                optimizer.step()
                if name == 'Transformer':
                    optimizer.zero_grad()
        scheduler.step()
    return model

def train_sequence(name, data_path, doi_path):
    data = seq_read_windows(data_path, doi_path)
    train, test = seq_forward_split(data, seq_known_indices(data), 0.8, 1.0, min_days=12)
    params = SETTINGS[name]
    config_type = {'LSTM': lstm_TrainingConfig, 'GRU': gru_TrainingConfig, 'Transformer': transformer_TrainingConfig}[name]
    config = config_type(**{k: params[k] for k in config_type._fields})
    prep = seq_fit_preprocessor(data, train)
    train_x, test_x = (seq_transform_windows(data, prep, train), seq_transform_windows(data, prep, test))
    scaler = StandardScaler().fit(data.targets[train])
    train_ctx, test_ctx = (np.empty((len(train), 0), dtype=np.float32), np.empty((len(test), 0), dtype=np.float32))
    model = fit_sequence(name, config, train_x, train_ctx, scaler.transform(data.targets[train]), params['epochs'])
    predicted = scaler.inverse_transform(seq_predict_sequences(model, test_x, test_ctx))[:, -1]
    return {'model': model.cpu(), 'config': config, 'preprocessor': prep, 'target_scaler': scaler, 'test_row_ids': data.row_ids[test], 'test_truth': data.targets[test, -1], 'test_predictions': predicted}

def metrics(result):
    truth, predicted = (result['test_truth'], result['test_predictions'])
    return {'target': 'NRE', 'n': len(truth), 'R2': float(r2_score(truth, predicted)), 'MAE': float(mean_absolute_error(truth, predicted)), 'RMSE': float(np.sqrt(mean_squared_error(truth, predicted)))}

def train(name, data_path=Path('data/DATA.csv'), doi_path=Path('data/DATA_doi.xlsx')):
    with threadpool_limits(limits=1):
        if name in ('KNN', 'RF', 'XGBoost'):
            return {'KNN': train_knn, 'RF': train_rf, 'XGBoost': train_xgboost}[name](data_path)
        return train_sequence(name, data_path, doi_path)

def model_artifact(result):
    artifact = {k: v for k, v in result.items() if k not in ('test_truth', 'test_predictions', 'test_row_ids')}
    if 'data' in artifact:
        artifact['data'] = artifact['data'].drop(columns=TARGETS, errors='ignore')
    if 'forests' in artifact:
        artifact['forests'] = {target: forests._replace(members=[member._replace(batch=member.batch._replace(train_y=np.empty(0)), score=member.score._replace(predicted=np.empty(0))) for member in forests.members]) for target, forests in artifact['forests'].items()}
    return artifact

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['KNN', 'RF', 'XGBoost', 'LSTM', 'GRU', 'Transformer'])
    parser.add_argument('--data', type=Path, default=Path('data/DATA.csv'))
    parser.add_argument('--doi', type=Path, default=Path('data/DATA_doi.xlsx'))
    parser.add_argument('--model-dir', type=Path, default=Path('models'))
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()
    result = train(args.model, args.data, args.doi)
    print(json.dumps({'model': args.model, 'metrics': metrics(result)}, allow_nan=False), flush=True)
    if not args.no_save:
        args.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_artifact(result), args.model_dir / f'{args.model}.joblib', compress=3)
if __name__ == '__main__':
    import train_models
    train_models.main()
