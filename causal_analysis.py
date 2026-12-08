import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
FEATURES = ['R_types', 'S_types', 'Volume', 'Day', 'pH', 'Aeration_ratio', 'DO', 'Aeration_rate', 'HRT', 'Temperature', 'I_COD', 'I_NH3_N', 'I_NO2_N']
NOMINAL = ['R_types', 'S_types']
THRESHOLDS = {'DO': 0.5, 'Temperature': 20.0, 'HRT': 12.0, 'pH': 7.0, 'I_NH3_N': 200.0, 'I_COD': 75.0}

def load_data(data_path=Path('data/DATA.csv'), doi_path=Path('data/DATA_doi.xlsx')):
    data = pd.read_csv(data_path, encoding='utf-8-sig')
    mapping = pd.read_excel(doi_path, dtype=str, keep_default_na=False)
    required = ['project_id', *FEATURES, 'NRE']
    if data.columns.has_duplicates or not set(required).issubset(data.columns):
        raise ValueError
    if not mapping.project_id.is_unique or data.project_id.isna().any():
        raise ValueError
    doi = mapping.set_index('project_id').doi
    if not doi.reindex(data.project_id.unique()).fillna('').str.strip().ne('').all():
        raise ValueError
    for column in NOMINAL:
        values = data[column].astype('string').astype(object)
        data[column] = values.where(values.notna(), np.nan)
    for column in [c for c in FEATURES if c not in NOMINAL] + ['NRE']:
        data[column] = pd.to_numeric(data[column], errors='raise')
        if np.isinf(data[column].to_numpy(dtype=float)).any():
            raise ValueError
    if not np.isfinite(data.NRE).all():
        raise ValueError
    train, test = train_test_split(np.arange(len(data)), test_size=0.2, random_state=42)
    order = np.concatenate([train, test])
    return (data.iloc[order].reset_index(drop=True), len(train), order + 1)

def fit_effect(frame, outcome, source, threshold, trees, predict_frame=None, target=None, fold_labels=None, drop_empty=False):
    treatment = frame[source].gt(threshold).astype(int).to_numpy()
    if np.bincount(treatment, minlength=2).min() < 2:
        raise ValueError
    cov = frame.drop(columns=[source, target], errors='ignore')
    available = [c for c in cov if not drop_empty or cov[c].notna().any()]
    numeric = [c for c in available if c not in NOMINAL]
    categorical = [c for c in available if c in NOMINAL]
    pre = ColumnTransformer([('num', SimpleImputer(strategy='median'), numeric), ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical)])
    matrix = pre.fit_transform(cov)
    cv = 2
    if fold_labels is not None:
        fold_labels = np.asarray(fold_labels)
        if len(fold_labels) != len(frame) or (fold_labels < 0).any():
            raise ValueError
        cv = [(np.flatnonzero(fold_labels != i), np.flatnonzero(fold_labels == i)) for i in (0, 1)]
        for training, held_out in cv:
            if not len(held_out) or np.bincount(treatment[training], minlength=2).min() < 2:
                raise ValueError
    model = CausalForestDML(n_estimators=trees, max_depth=10, min_samples_leaf=10, random_state=42, n_jobs=1, discrete_treatment=True, cv=cv)
    model.fit(Y=np.asarray(outcome), T=treatment, X=matrix)
    predict_frame = frame if predict_frame is None else predict_frame
    prediction = pre.transform(predict_frame.drop(columns=[source, target], errors='ignore'))
    return (model.effect(prediction, T0=0, T1=1).ravel(), model, pre, matrix)

def network_edges(train, primary_ate):
    water = ['I_COD', 'I_NH3_N', 'I_NO2_N']
    control = ['pH', 'Temperature', 'HRT', 'DO', 'Aeration_rate', 'Aeration_ratio', 'Volume']
    links = [(source, target) for source in water for target in control]
    links += [(source, 'pH') for source in control if source != 'pH']
    links += [(source, 'NRE') for source in control]
    edges, models = ([], {})
    for source, target in links:
        exposure = train[source].to_numpy(dtype=float)
        threshold = primary_thresholds().get(source, float(np.nanmedian(exposure)))
        basis = 'DO_ATE_THRESHOLD' if source == 'DO' else 'TREATMENT_CONFIG' if source in THRESHOLDS else 'development_median'
        valid = np.isfinite(exposure) & np.isfinite(train[target])
        frame = train.loc[valid]
        shared = target == 'NRE' and source in primary_ate
        if shared:
            frame = train
        counts = np.bincount(frame[source].gt(threshold).astype(int), minlength=2)
        edge = dict(source=source, target=target, threshold=threshold, threshold_source=basis, treatment_contrast=f'> {threshold:.10g} vs ≤ {threshold:.10g}', n_control=int(counts[0]), n_treated=int(counts[1]), ate=np.nan, status='insufficient_arms', evaluation_population='development', n_evaluation=len(frame))
        if shared:
            edge.update(ate=primary_ate[source]['ate'], status='ok', evaluation_population='all_samples', n_evaluation=primary_ate[source]['n_evaluation'])
        elif min(counts) >= 2:
            cate, model, pre, _ = fit_effect(frame[FEATURES], frame[target], source, threshold, 200, target=target, drop_empty=True)
            edge.update(ate=float(cate.mean()), status='ok' if np.isfinite(cate.mean()) else 'nonfinite_ate')
            models[f'{source}|{target}'] = (model, pre)
        edges.append(edge)
    return (edges, models)

def original_folds(treatment):
    labels = np.empty(len(treatment), dtype=int)
    for i, (_, held_out) in enumerate(StratifiedKFold(2, shuffle=True, random_state=42).split(np.ones((len(treatment), 1)), treatment)):
        labels[held_out] = i
    return labels

def weighted_mean(values, weights):
    valid = np.isfinite(values) & (weights > 0)
    return float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan

def populations(n, n_train, scenarios, variable, values):
    training = np.arange(n) < n_train
    masks = {'training': training, 'all': np.ones(n, bool)}
    masks.update({f'Scenario {i + 1}': scenarios == i for i in range(3)})
    if variable == 'HRT':
        for i in range(3):
            mask = (scenarios == i) & training
            masks[f'figure7c|S{i + 1}|all_CATE'] = mask
            masks[f'figure7c|S{i + 1}|positive_CATE'] = mask & (values > 0)
    return masks

def estimand_key(variable, population):
    return population if population.startswith('figure7c|') else f'main|{variable}|{population}'

def bootstrap_targets(data, n_train, results):
    projects = np.sort(data.project_id.unique())
    codes = pd.Categorical(data.project_id, categories=projects).codes
    train = data.iloc[:n_train]
    points, sources, folds = ({}, {}, {})
    for variable, threshold in THRESHOLDS.items():
        folds[f'main|{variable}'] = original_folds(train[variable].gt(threshold).astype(int))
        if primary_thresholds()[variable] != threshold:
            folds[f'ate|{variable}'] = original_folds(train[variable].gt(primary_thresholds()[variable]).astype(int))
        key = f'ate|{variable}|all'
        points[key], sources[key] = (results['primary_ate'][variable]['ate'], len(projects))
        values = results['effects'][variable]['cate_all']
        for population, mask in populations(len(data), n_train, results['scenario_labels'], variable, values).items():
            key = estimand_key(variable, population)
            points[key] = float(values[mask].mean()) if mask.any() else np.nan
            sources[key] = len(np.unique(codes[mask]))
    for edge in results['network_edges']:
        key = f"network|{edge['source']}|{edge['target']}"
        points[key] = edge['ate']
        if edge['evaluation_population'] == 'all_samples':
            sources[key] = len(projects)
            continue
        valid = np.isfinite(train[edge['source']]) & np.isfinite(train[edge['target']])
        labels = np.full(n_train, -1, dtype=int)
        labels[valid] = original_folds(train.loc[valid, edge['source']].gt(edge['threshold']).astype(int))
        folds[key] = labels
        sources[key] = train.loc[valid, 'project_id'].nunique()
    return (points, sources, folds)

def summarize_bootstrap(points, sources, draws, requested):
    intervals = []
    for key, point in points.items():
        samples = np.asarray(draws[key], dtype=float)
        samples = samples[np.isfinite(samples)]
        status = 'fewer_than_five_sources' if sources[key] < 5 else 'too_many_failed_replicates' if len(samples) < np.ceil(0.95 * requested) else 'smoke_only_fewer_than_399_replicates' if requested < 399 else 'ok'
        lower, upper = np.quantile(samples, [0.025, 0.975]) if status == 'ok' else (np.nan, np.nan)
        intervals.append(dict(key=key, estimate=point, ci_low=float(lower), ci_high=float(upper), sources=int(sources[key]), valid_replicates=len(samples), requested_replicates=requested, ci_status=status, ci_method='95% source-project pairs bootstrap with model refitting'))
    return intervals

def bootstrap_intervals(data, n_train, results, replicates=999, seed=20261203, replicate_ids=None):
    projects = np.sort(data.project_id.unique())
    codes = pd.Categorical(data.project_id, categories=projects).codes
    train = data.iloc[:n_train]
    scenarios = results['scenario_labels']
    points, sources, folds = bootstrap_targets(data, n_train, results)
    draws, failures = ({key: [] for key in points}, [])
    ids = list(range(replicates)) if replicate_ids is None else list(replicate_ids)
    if not ids or len(set(ids)) != len(ids) or any((i < 0 for i in ids)):
        raise ValueError
    shared = {e['source']: f"network|{e['source']}|{e['target']}" for e in results['network_edges'] if e['evaluation_population'] == 'all_samples'}
    for replicate in ids:
        counts = np.random.default_rng(np.random.SeedSequence([seed, replicate])).multinomial(len(projects), np.full(len(projects), 1 / len(projects)))
        index = np.repeat(np.arange(n_train), counts[codes[:n_train]])
        boot = train.iloc[index].reset_index(drop=True)
        weights = counts[codes]
        for variable, threshold in THRESHOLDS.items():
            values = None
            try:
                values, _, _, _ = fit_effect(boot[FEATURES], boot.NRE, variable, threshold, 300, predict_frame=data[FEATURES], fold_labels=folds[f'main|{variable}'][index], drop_empty=True)
                for population, mask in populations(len(data), n_train, scenarios, variable, values).items():
                    draws[estimand_key(variable, population)].append(weighted_mean(values[mask], weights[mask]))
            except Exception as error:
                failures.append(dict(replicate=replicate, key=f'main|{variable}', error=f'{type(error).__name__}: {error}'))
            if values is None and primary_thresholds()[variable] == threshold:
                continue
            key = f'ate|{variable}|all'
            try:
                if primary_thresholds()[variable] != threshold:
                    values, _, _, _ = fit_effect(boot[FEATURES], boot.NRE, variable, primary_thresholds()[variable], 300, predict_frame=data[FEATURES], fold_labels=folds[f'ate|{variable}'][index], drop_empty=True)
                value = weighted_mean(values, weights)
                draws[key].append(value)
                if variable in shared:
                    draws[shared[variable]].append(value)
            except Exception as error:
                failures.append(dict(replicate=replicate, key=key, error=f'{type(error).__name__}: {error}'))
        for edge in results['network_edges']:
            if edge['evaluation_population'] == 'all_samples':
                continue
            key = f"network|{edge['source']}|{edge['target']}"
            valid = np.isfinite(boot[edge['source']]) & np.isfinite(boot[edge['target']])
            try:
                values, _, _, _ = fit_effect(boot.loc[valid, FEATURES], boot.loc[valid, edge['target']], edge['source'], edge['threshold'], 200, target=edge['target'], fold_labels=folds[key][index][valid], drop_empty=True)
                draws[key].append(float(values.mean()))
            except Exception as error:
                failures.append(dict(replicate=replicate, key=key, error=f'{type(error).__name__}: {error}'))
    intervals = summarize_bootstrap(points, sources, draws, len(ids))
    for record in intervals:
        parts = record['key'].split('|')
        if parts[0] in ('main', 'ate'):
            record['threshold'] = (THRESHOLDS if parts[0] == 'main' else primary_thresholds())[parts[1]]
        elif parts[0] == 'network':
            record['threshold'] = next((e['threshold'] for e in results['network_edges'] if e['source'] == parts[1] and e['target'] == parts[2]))
    return dict(intervals=intervals, failures=failures, samples=draws, seed=seed, replicate_ids=ids)

def primary_thresholds():
    return {**THRESHOLDS, 'DO': 0.6}

def run(data_path=Path('data/DATA.csv'), doi_path=Path('data/DATA_doi.xlsx'), network=False, bootstrap=0, bootstrap_seed=20261203, save_models=None):
    if bootstrap < 0:
        raise ValueError
    data, n_train, row_ids = load_data(data_path, doi_path)
    train = data.iloc[:n_train]
    effects, models, primary_ate, primary_models = ({}, {}, {}, {})
    for variable, threshold in THRESHOLDS.items():
        cate, model, pre, matrix = fit_effect(train[FEATURES], train.NRE, variable, threshold, 300, predict_frame=data[FEATURES])
        effects[variable] = dict(cate_all=cate)
        models[variable] = (model, pre)
        if primary_thresholds()[variable] != threshold:
            ate_cate, ate_model, ate_pre, _ = fit_effect(train[FEATURES], train.NRE, variable, primary_thresholds()[variable], 300, predict_frame=data[FEATURES])
        else:
            ate_cate, ate_model, ate_pre = (cate, model, pre)
        evaluation = ate_pre.transform(data[FEATURES].drop(columns=[variable]))
        try:
            lower, upper = ate_model.ate_interval(evaluation, T0=0, T1=1, alpha=0.05)
            lower, upper = (float(lower), float(upper))
        except Exception:
            lower, upper = (np.nan, np.nan)
        primary_ate[variable] = dict(ate=float(ate_cate.mean()), threshold=primary_thresholds()[variable], forest_ci_low=lower, forest_ci_high=upper, evaluation_population='all_samples', n_evaluation=len(data), n_fit=n_train, outcome_unit='NRE percentage points', ci_method='CausalForestDML ate_interval, alpha=0.05')
        primary_models[variable] = (ate_model, ate_pre)
    matrix = pd.DataFrame({f'CATE_{v}': effects[v]['cate_all'] for v in THRESHOLDS})
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
    scenarios = kmeans.fit_predict(scaled)
    means = matrix.assign(Scenario=scenarios).groupby('Scenario').mean()
    shared_variables = [v for v in THRESHOLDS if v != 'DO']
    np.testing.assert_allclose(np.average(means[[f'CATE_{v}' for v in shared_variables]], axis=0, weights=np.bincount(scenarios, minlength=3)), [primary_ate[v]['ate'] for v in shared_variables], rtol=1e-12, atol=1e-12)
    edges, edge_models = network_edges(train, primary_ate) if network else ([], {})
    results = dict(row_ids=row_ids, n_train=n_train, n_test=len(data) - n_train, effects=effects, primary_ate=primary_ate, scenario_labels=scenarios, scenario_means=means.to_dict('index'), network_edges=edges, missing_treatment_rule='Missing exposure enters the control arm in main forests')
    if bootstrap:
        results['bootstrap'] = bootstrap_intervals(data, n_train, results, bootstrap, bootstrap_seed)
    if save_models is not None:
        import joblib
        path = Path(save_models)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(forests=models, primary_ate_forests=primary_models, network_forests=edge_models, cate_scaler=scaler, kmeans=kmeans, features=FEATURES, cate_thresholds=THRESHOLDS, ate_thresholds=primary_thresholds()), path)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', choices=['ate', 'scenario', 'network', 'bootstrap'], required=True)
    parser.add_argument('--treatment', choices=list(THRESHOLDS), required=True)
    parser.add_argument('--data', type=Path, default=Path('data/DATA.csv'))
    parser.add_argument('--doi', type=Path, default=Path('data/DATA_doi.xlsx'))
    parser.add_argument('--bootstrap', type=int, default=999)
    parser.add_argument('--save-models', type=Path)
    args = parser.parse_args()
    if args.analysis == 'bootstrap' and args.bootstrap < 1:
        parser.error('')
    result = run(args.data, args.doi, network=args.analysis == 'network', bootstrap=args.bootstrap if args.analysis == 'bootstrap' else 0, save_models=args.save_models)
    variable = args.treatment
    if args.analysis == 'ate':
        selected = result['primary_ate'][variable]
    elif args.analysis == 'scenario':
        selected = {str(i + 1): values['CATE_' + variable] for i, values in result['scenario_means'].items()}
    elif args.analysis == 'network':
        selected = [row for row in result['network_edges'] if row['source'] == variable]
    else:
        selected = next((row for row in result['bootstrap']['intervals'] if row['key'] == f'ate|{variable}|all'))

    def clean(value):
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, (float, np.floating)) and (not np.isfinite(value)):
            return None
        return value
    print(json.dumps(clean(selected), ensure_ascii=False, allow_nan=False))
if __name__ == '__main__':
    main()
