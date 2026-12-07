def explain_with_shap(predict_fn, background, sample, feature_names):
    """Optional SHAP explainer; caller supplies a trained model prediction function."""
    import shap
    explainer=shap.KernelExplainer(predict_fn,background)
    values=explainer.shap_values(sample)
    return {'feature_names':feature_names,'values':values}
