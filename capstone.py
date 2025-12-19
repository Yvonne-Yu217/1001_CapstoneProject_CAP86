import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    balanced_accuracy_score
)
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt


def genderAnalysis(data, threshold):
    tag_cols = [
    "tough_grader", "good_feedback", "respected", "lots_to_read", "participation_matters", "dont_skip_or_fail", "lots_of_hw", "inspirational", "pop_quiz", "accessible", "so_many_papers", "clear_grading", "hilarious", "test_heavey", "graded_by_few_things", "amazing_lectures", "caring", "extra_credit", "group_projects", "lecture_heavy"
]
    MIN_RATINGS = threshold
    df_clean = data[data['num_of_ratings'] >= MIN_RATINGS]
    df_clean['Gender'] = None
    df_clean.loc[(df_clean['male'] == 1) & (df_clean['female'] == 0), 'Gender'] = 'male'
    df_clean.loc[(df_clean['male'] == 0) & (df_clean['female'] == 1), 'Gender'] = 'female'
    print(f"Total samples after cleaning: {len(df_clean)}")
    print(f"Male samples: {len(df_clean[df_clean['Gender'] == 'male'])}")
    print(f"Female samples: {len(df_clean[df_clean['Gender'] == 'female'])}")
    print(df_clean.tail())

    male_df = df_clean[df_clean['Gender'] == 'male']
    female_df = df_clean[df_clean['Gender'] == 'female']

    tag_results = []

    for tag in tag_cols:
        # Normalize tags
        m_tags = male_df[tag] / male_df['num_of_ratings']
        f_tags = female_df[tag] / female_df['num_of_ratings']
        
        # Mann-Whitney U test
        stat, p = stats.mannwhitneyu(m_tags, f_tags, alternative='two-sided')
        
        # Mean difference (Male - Female)
        mean_diff = m_tags.mean() - f_tags.mean()
        
        tag_results.append({
            'Tag': tag,
            'p_value': p,
            'Mean_Diff': mean_diff
        })

        tag_results_df = pd.DataFrame(tag_results).sort_values(by='p_value')
        print("Top 3 Most Gendered Tags (Lowest p-value):")
        print(tag_results_df.head(3))

        print("\nTop 3 Least Gendered Tags (Highest p-value):")
        print(tag_results_df.tail(3))
        # --- Visualization for Task 4 ---
        # Plot Mean Difference for Significant Tags (p < 0.05)
        sig_tags = tag_results_df[tag_results_df['p_value'] < 0.05].sort_values('Mean_Diff')

        # Set up the plot style
        plt.style.use('ggplot') # Using ggplot style for better aesthetics
        plt.figure(figsize=(12, 10))

        # Create colors based on the sign of the difference
        # Red for Female (negative diff), Blue for Male (positive diff)
        colors = ['#d62728' if x < 0 else '#1f77b4' for x in sig_tags['Mean_Diff']]

        bars = plt.barh(sig_tags['Tag'], sig_tags['Mean_Diff'], color=colors, alpha=0.8)

        # Add a vertical line at 0
        plt.axvline(0, color='black', linewidth=1.2, linestyle='-')

        # Add labels and title
        plt.title('Task 4: Significant Gender Differences in Tag Frequencies\n(Male Mean - Female Mean)', fontsize=16, pad=20)
        plt.xlabel('Difference in Mean Normalized Frequency', fontsize=14)
        plt.ylabel('Tag', fontsize=14)

        # Add annotations to indicate direction
        plt.text(sig_tags['Mean_Diff'].min()/2, len(sig_tags)-1, '← More Female', 
                ha='center', va='center', color='#d62728', fontweight='bold', fontsize=12)
        plt.text(sig_tags['Mean_Diff'].max()/2, len(sig_tags)-1, 'More Male →', 
                ha='center', va='center', color='#1f77b4', fontweight='bold', fontsize=12)

        # Customize ticks
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)

        # Add grid
        plt.grid(axis='x', linestyle='--', alpha=0.7)

        # Save the plot
        plt.tight_layout()
        plt.savefig('gender_tags.png', dpi=300)

        m_diff = male_df['avg_difficulty']
        f_diff = female_df['avg_difficulty']

        stat_diff, p_diff = stats.mannwhitneyu(m_diff, f_diff, alternative='two-sided')
        print(f"Mann-Whitney U p-value for Difficulty: {p_diff:.4f}")

        # --- Visualization for Task 5 ---
        plt.figure(figsize=(8, 8))
        # Create a boxplot with custom colors
        box = plt.boxplot([m_diff, f_diff], labels=['male', 'female'], patch_artist=True,
                    widths=0.6, showmeans=True, 
                    meanprops={"marker":"o", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":"8"})

        # Set colors for boxes
        colors = ['#1f77b4', '#d62728'] # Blue for Male, Red for Female
        for patch, color in zip(box['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Customize other elements
        for median in box['medians']:
            median.set(color='black', linewidth=2)

        plt.title('Task 5: Distribution of Average Difficulty by Gender', fontsize=16, pad=20)
        plt.ylabel('Average Difficulty Score', fontsize=14)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tick_params(axis='both', which='major', labelsize=12)

        plt.tight_layout()
        plt.savefig('difficulty_boxplot.png', dpi=300)
        print("Saved plot: difficulty_boxplot.png")

        def bootstrap_ci_diff(group1, group2, n_bootstrap=10000, alpha=0.05):
            diffs = []
            n1 = len(group1)
            n2 = len(group2)
            g1 = group1.to_numpy()
            g2 = group2.to_numpy()
            
            for _ in range(n_bootstrap):
                s1 = np.random.choice(g1, size=n1, replace=True)
                s2 = np.random.choice(g2, size=n2, replace=True)
                diffs.append(np.mean(s1) - np.mean(s2))
                
            lower = np.percentile(diffs, (alpha/2) * 100)
            upper = np.percentile(diffs, (1 - alpha/2) * 100)
            mean_diff = np.mean(diffs)
            return mean_diff, lower, upper, diffs

        mean_est, lower, upper, diffs = bootstrap_ci_diff(m_diff, f_diff)
        print(f"Estimated Difference (Male - Female): {mean_est:.4f}")
        print(f"95% Bootstrap CI: [{lower:.4f}, {upper:.4f}]")

        # --- Visualization for Task 6 ---
        plt.figure(figsize=(12, 7))
        # Plot histogram
        plt.hist(diffs, bins=50, color='#2ca02c', edgecolor='white', alpha=0.6, density=True, label='Bootstrap Distribution')

        # Add lines for CI and Mean
        plt.axvline(lower, color='#d62728', linestyle='--', linewidth=2.5, label=f'Lower 95% CI: {lower:.4f}')
        plt.axvline(upper, color='#d62728', linestyle='--', linewidth=2.5, label=f'Upper 95% CI: {upper:.4f}')
        plt.axvline(mean_est, color='black', linewidth=3, label=f'Mean Diff: {mean_est:.4f}')
        plt.axvline(0, color='gray', linestyle=':', linewidth=2, label='Zero Difference')

        # Add shaded area for CI
        plt.axvspan(lower, upper, color='yellow', alpha=0.1)

        plt.title('Task 6: Bootstrap Distribution of Difference in Mean Difficulty\n(Male - Female)', fontsize=16, pad=20)
        plt.xlabel('Difference in Means (Male - Female)', fontsize=14)
        plt.ylabel('Density', fontsize=14)
        plt.legend(fontsize=12, loc='upper right')
        plt.grid(axis='y', alpha=0.3)
        plt.tick_params(axis='both', which='major', labelsize=12)

        plt.tight_layout()
        plt.savefig('bootstrap_diff.png', dpi=300)
        print("Saved plot: bootstrap_diff.png")

        # --- Extra Credit: Gender vs Major ---
        print("\n--- Extra Credit: Gender Distribution by Major ---")
        top_majors = df_clean['major'].value_counts().head(5).index
        df_top_majors = df_clean[df_clean['major'].isin(top_majors)]

        contingency_table = pd.crosstab(df_top_majors['major'], df_top_majors['Gender'])
        chi2, p_chi2, dof, expected = stats.chi2_contingency(contingency_table)

        print("\nGender Distribution in Top 5 Majors:")
        print(contingency_table)
        print(f"Chi-square p-value: {p_chi2}")

        # --- Visualization for Extra Credit ---
        # Stacked Bar Chart
        ax = contingency_table.plot(kind='bar', stacked=True, figsize=(12, 8), color=['#d62728', '#1f77b4'], alpha=0.8)

        plt.title('Extra Credit: Gender Distribution in Top 5 Majors', fontsize=16, pad=20)
        plt.xlabel('Major', fontsize=14)
        plt.ylabel('Count of Professors', fontsize=14)
        plt.legend(title='Gender', fontsize=12, title_fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.5)

        # Add value labels
        for c in ax.containers:
            ax.bar_label(c, label_type='center', color='white', fontweight='bold')

        plt.tight_layout()
        plt.savefig('ec_gender_major.png', dpi=300)
        print("Saved plot: gender_major.png")


def Vif(data):
    X_vif = data.copy()
    X_vif = data.replace([np.inf, -np.inf], np.nan).dropna()
    # Compute VIFs
    vif_df = pd.DataFrame({
        "Variable": X_vif.columns,
        "VIF": [variance_inflation_factor(X_vif.values, i)
                for i in range(X_vif.shape[1])]
    })

    # Optional: drop intercept from interpretation (recommended)
    vif_df_no_const = vif_df[vif_df["Variable"] != "const"].copy()

    # Sort by VIF descending
    vif_df_no_const = vif_df_no_const.sort_values("VIF", ascending=False)

    # Round for readability
    vif_df_no_const["VIF"] = vif_df_no_const["VIF"].round(2)

    # Reset index for a clean table
    vif_df_no_const = vif_df_no_const.reset_index(drop=True)
    return vif_df_no_const


#linear model
def linear(data, y, X, random_seed=16833099):
    reg_data = pd.concat([y.rename("y"), X, data[["major", "university"]]], axis=1)
    reg_data = reg_data.replace([np.inf, -np.inf], np.nan)

    reg_data_ols = reg_data.dropna().reset_index(drop=True)

    # y (aligned with X)
    y_ols = reg_data_ols["y"].astype(float)

    # X (numeric only) + intercept
    X_ols = reg_data_ols[X.columns].select_dtypes(include=[np.number]).copy()
    X_ols = pd.DataFrame(
        StandardScaler().fit_transform(X_ols),
        columns=X_ols.columns
    )
    X_ols = sm.add_constant(X_ols)

    # cluster labels
    major_codes = reg_data_ols["major"].astype("category").cat.codes.to_numpy()
    univ_codes  = reg_data_ols["university"].astype("category").cat.codes.to_numpy()
    groups = np.column_stack([major_codes, univ_codes])

    model = sm.OLS(y_ols, X_ols).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups}
    )
    return model, X_ols, y_ols


def modelSummaryandEval(model, X, y):

    coef_df = pd.DataFrame({
        "Coef.": model.params,
        "Std. Err.": model.bse,
        "z": model.tvalues,
        "P>|z|": model.pvalues,
    })
    # Confidence intervals
    ci = model.conf_int()
    coef_df["CI 2.5%"] = ci[0]
    coef_df["CI 97.5%"] = ci[1]

    # Significance stars
    def star(p):
        if p < 0.01:
            return "***"
        elif p < 0.05:
            return "**"
        elif p < 0.1:
            return "*"
        else:
            return ""

    coef_df["Sig."] = coef_df["P>|z|"].apply(star)

    coef_df = coef_df[
    ["Coef.", "Std. Err.", "z", "P>|z|", "Sig.", "CI 2.5%", "CI 97.5%"]
]

    # Round for readability
    coef_df = coef_df.round({
        "Coef.": 4,
        "Std. Err.": 4,
        "z": 2,
        "P>|z|": 4,
        "CI 2.5%": 4,
        "CI 97.5%": 4,
    })

    y_hat = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, y_hat))

    # Basic model stats (do NOT call model.fvalue or model.f_pvalue)
    print("\nModel stats:")
    print(f"N: {int(model.nobs)}")
    print(f"DF model: {int(model.df_model)}")
    print(f"DF resid: {int(model.df_resid)}")
    print(f"R-squared: {model.rsquared:.2f}")
    print(f"Adj. R-squared: {model.rsquared_adj:.2f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"Covariance type: {model.cov_type}")

    return coef_df


def classification(models_dic, scale_pos_weight):
    models_dic["LogReg"] = LogisticRegression(
    max_iter=3000,
    class_weight="balanced",
    n_jobs=None
)
    
    models_dic["RandomForest"] = RandomForestClassifier(
    n_estimators=600,
    random_state=16833099,
    class_weight="balanced_subsample",
    min_samples_leaf=2,
    n_jobs=-1
)
    models_dic["XGBoost"] = XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=16833099,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight
    )
    return models_dic

def plotAUC(best_pipe, X_test, y_test, save_path):
    proba = best_pipe.predict_proba(X_test)[:, 1]
    # ROC components
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    auc_score = roc_auc_score(y_test, proba)

    # Plot
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"XGBoost (AUROC = {auc_score:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve –  XGBoost Model")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()





def main():

    qual_df = pd.read_csv('rmpCapstoneQual.csv').reset_index()
    qual_df.columns = ["pf_id", "major", "university", "state"]
    tag_df = pd.read_csv('rmpCapstoneTags.csv').reset_index()
    tag_df.columns = ["pf_id", "tough_grader", "good_feedback", "respected", "lots_to_read", "participation_matters", "dont_skip_or_fail", "lots_of_hw", "inspirational", "pop_quiz", "accessible", "so_many_papers", "clear_grading", "hilarious", "test_heavey", "graded_by_few_things", "amazing_lectures", "caring", "extra_credit", "group_projects", "lecture_heavy"]
    num_df = pd.read_csv('rmpCapstoneNum.csv').reset_index()
    num_df.columns=["pf_id", "avg_rating", "avg_difficulty", "num_of_ratings", "if_pepper", "proportion_of_retake", "num_of_ratings_from_online_class", "male", "female"]
    df = pd.merge(num_df, qual_df, on = "pf_id")
    df = pd.merge(df, tag_df, on = "pf_id")

    #problem 4 - 6 + extra credit
    genderAnalysis(df,5)

    #problem 7 - 10
    # covariance 
    cov_matrix = df.select_dtypes(include=[np.number]).corr()
    cov_matrix.to_csv('cov_matrix.csv', index = False)

    #vif: numerical variables
    vif_df7 = Vif(df[['avg_difficulty', 'num_of_ratings', 'if_pepper',
       'proportion_of_retake', 'num_of_ratings_from_online_class', 'male',
       'female']])
    vif_df7.to_csv('vif_17.csv', index=False)
    y7 = df['avg_rating']
    X7 = df[["avg_difficulty", "num_of_ratings", "if_pepper", "proportion_of_retake", "num_of_ratings_from_online_class", "male", "female"]].select_dtypes(include=[np.number]).copy()
    model7, X7_ols, y7_ols = linear(df, y7, X7)
    coef7 = modelSummaryandEval(model7, X7_ols, y7_ols)
    coef7.to_csv('coefficient_q7.csv', index = False)
    
    y8 = df['avg_rating']
    X8 = df[["tough_grader", "good_feedback", "respected", "lots_to_read", "participation_matters", "dont_skip_or_fail", "lots_of_hw", "inspirational", "pop_quiz", "accessible", "so_many_papers", "clear_grading", "hilarious", "test_heavey", "graded_by_few_things", "amazing_lectures", "caring", "extra_credit", "group_projects", "lecture_heavy"]].select_dtypes(include=[np.number]).copy()
    vif_df8 = Vif(X8)
    vif_df8.to_csv('vif_df8.csv', index = False)
    model8, X8_ols, y8_ols = linear(df, y8, X8)
    coef8 = modelSummaryandEval(model8, X8_ols, y8_ols)
    coef8.to_csv('coefficient_q8.csv', index = False)

    y9 = df['avg_difficulty']
    X9 = X8
    model9, X9_ols, y9_ols = linear(df, y9, X9)
    coef9 = modelSummaryandEval(model9, X9_ols, y9_ols)
    coef9.to_csv('coefficient_q9.csv', index = False)
    
    df10 = df.loc[~df["if_pepper"].isna()].copy()
    y10 = df10["if_pepper"].astype(int)
    drop_cols = [c for c in ["if_pepper", "pf_id"] if c in df10.columns]
    X10 = df10.drop(columns=drop_cols)
    num_cols = X10.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X10.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
    X10, y10, test_size=0.20, random_state=16833099, stratify=y10
)
    pos_rate = y_train.mean()
    print(f"Train positive rate: {pos_rate:.4f}  (n={len(y_train)})")
    scale_pos_weight = (1 - pos_rate) / max(pos_rate, 1e-9)
    
    numeric_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())  # helps logistic a lot; trees are fine with it too
])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop"
    )

    classification_models = {}
    classification_models = classification(classification_models, scale_pos_weight)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=16833099)
    scoring = {"auroc": "roc_auc", "auprc": "average_precision", "bal_acc": "balanced_accuracy"}

    cv_summary = []
    for name, clf in classification_models.items():
        pipe = Pipeline(steps=[("prep", preprocess), ("clf", clf)])
        out = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise")
        cv_summary.append({
            "model": name,
            "cv_AUROC_mean": out["test_auroc"].mean(),
            "cv_AUROC_std": out["test_auroc"].std(),
            "cv_AUPRC_mean": out["test_auprc"].mean(),
            "cv_AUPRC_std": out["test_auprc"].std(),
            "cv_bal_acc_mean": out["test_bal_acc"].mean(),
        })

    cv_df = pd.DataFrame(cv_summary).sort_values("cv_AUROC_mean", ascending=False)
    cv_df.to_csv('cv_df.csv', index = False)

    best_name = cv_df.iloc[0]["model"]
    best_clf = classification_models[best_name]
    print(f"\nBest by CV AUROC: {best_name}")

    best_pipe = Pipeline(steps=[("prep", preprocess), ("clf", best_clf)])
    best_pipe.fit(X_train, y_train)
    proba = best_pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("\nTEST METRICS")
    print("AUROC:", roc_auc_score(y_test, proba))
    print("AUPRC:", average_precision_score(y_test, proba))
    print("Balanced Accuracy:", balanced_accuracy_score(y_test, pred))
    print("\nConfusion matrix:\n", confusion_matrix(y_test, pred))
    print("\nClassification report:\n", classification_report(y_test, pred, digits=4))

    plotAUC(best_pipe, X_test, y_test, 'AUC_of_best_model.png')

if __name__ == "__main__":
    main()