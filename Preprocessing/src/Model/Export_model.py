import joblib
import pathlib


model = joblib.load(r"D:\2026-2027\CryCare\Implementation\output\model\_LogisticModel.joblib")

scalar = model.named_steps["scaler"]
clf = model.named_steps["clf"]

means = scalar.mean_
scales = scalar.scale_
weights = clf.coef_[0]
intercept = clf.intercept_[0]


Exported =f"""
#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H
#define FEATURE_DIM {len(weights)}
// 1. Tham số chuẩn hóa StandardScaler
static const float SCALER_MEAN[FEATURE_DIM] = {{
    {", ".join(f"{x:.8f}f" for x in means)}
}};
static const float SCALER_SCALE[FEATURE_DIM] = {{
    {", ".join(f"{x:.8f}f" for x in scales)}
}};
// 2. Trọng số Logistic Regression
static const float MODEL_WEIGHTS[FEATURE_DIM] = {{
    {", ".join(f"{x:.8f}f" for x in weights)}
}};
static const float MODEL_INTERCEPT = {intercept:.8f}f;
#endif // MODEL_WEIGHTS_H
"""

with open(r"D:\2026-2027\CryCare\Implementation\output\model\Exported_Feature.h", "w", encoding="utf-8") as f:
    f.write(Exported)
    
    
