import argparse
import json
from pathlib import Path
import joblib
import numpy as np

def tree_shap(pipeline, query):
    import shap
    prep = pipeline.named_steps['prep']
    encoded = np.asarray(prep.transform(query), dtype=float)
    estimator = pipeline.named_steps['rf']
    explainer = shap.TreeExplainer(estimator, feature_perturbation='tree_path_dependent')
    values = np.asarray(explainer.shap_values(encoded), dtype=float)
    if values.shape == (*encoded.shape, 1):
        values = values[..., 0]
    base = np.asarray(explainer.expected_value, dtype=float).ravel()
    if values.shape != encoded.shape or base.size != 1:
        raise ValueError
    if not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError
    return (values, float(base[0]), list(prep.get_feature_names_out()), encoded)

def explain(artifact, scope='training', component=1):
    forests = artifact['forests']['NRE']
    if scope == 'training':
        if not 1 <= component <= len(forests.members):
            raise ValueError
        member = forests.members[component - 1]
        values, base, names, _ = tree_shap(member.forest, member.batch.train_x)
        predictions = member.forest.predict(member.batch.train_x)
        base = np.full(len(values), base)
        anchor = np.zeros(len(values))
        names = [name.removeprefix('numeric__').removeprefix('categorical__') for name in names]
        row_ids = None
    elif scope == 'final-test':
        from train_models import rf_lead_bands, rf_predict_full_nre
        remaining = 1.0 - np.asarray(forests.local_weight, dtype=float)
        if forests.local_forests or np.any(remaining != 1.0):
            raise ValueError
        test = artifact['data'].iloc[artifact['test_indices']]
        row_ids = test['row_id'].to_numpy()
        predictions = rf_predict_full_nre(artifact['bundle'], test)
        base = np.zeros(len(test))
        anchor = np.zeros(len(test))
        contributions = {}
        for member in forests.members:
            part, expectation, part_names, _ = tree_shap(member.forest, member.batch.predict_x)
            weight = np.asarray(member.weight, dtype=float)
            if weight.shape != base.shape or part.shape[0] != len(test):
                raise ValueError
            scale = weight.copy()
            anchor_name = member.score.config.anchor
            if anchor_name is not None:
                lead = rf_lead_bands(member.batch.predict_x['days_since_history'])
                scale *= member.score.correction[lead]
                anchor += weight * member.batch.predict_x[anchor_name].to_numpy(dtype=float)
            base += scale * expectation
            for column, name in enumerate(part_names):
                if name not in contributions:
                    contributions[name] = np.zeros(len(test))
                contributions[name] += scale * part[:, column]
        names = list(contributions)
        values = np.column_stack(list(contributions.values()))
    else:
        raise ValueError
    predictions = np.asarray(predictions, dtype=float)
    reconstructed = base + anchor + values.sum(axis=1)
    if predictions.shape != base.shape or not np.isfinite(predictions).all() or (not len(predictions)):
        raise ValueError
    np.testing.assert_allclose(reconstructed, predictions, rtol=1e-06, atol=1e-05)
    return {'values': values, 'base_values': base, 'history_anchor': anchor, 'feature_names': names, 'row_ids': row_ids, 'predictions': predictions, 'reconstructed': reconstructed, 'max_abs_reconstruction_error': float(np.max(np.abs(reconstructed - predictions))), 'scope': scope, 'component': component if scope == 'training' else 'global'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=Path('models/RF.joblib'))
    parser.add_argument('--scope', choices=['training', 'final-test'], required=True)
    parser.add_argument('--component', type=int)
    args = parser.parse_args()
    if args.scope == 'final-test' and args.component is not None:
        parser.error('')
    result = explain(joblib.load(args.model), args.scope, 1 if args.component is None else args.component)
    importance = np.abs(result['values']).mean(axis=0)
    order = np.argsort(-importance, kind='stable')[:5]
    print(json.dumps({'scope': args.scope, 'component': result['component'], 'max_abs_reconstruction_error': result['max_abs_reconstruction_error'], 'top_features': [{'feature': result['feature_names'][i], 'value': float(importance[i])} for i in order]}, ensure_ascii=False, allow_nan=False))
if __name__ == '__main__':
    main()
