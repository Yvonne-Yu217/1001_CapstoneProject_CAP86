import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os

# Set seed for reproducibility (using N-number placeholder)
np.random.seed(16833099)

# --- Part 1: Data Loading & Integration (Usable for Tasks 1-10) ---

# Load datasets
# Assuming files are in the same directory
try:
    df_num = pd.read_csv('rmpCapstoneNum.csv', header=None)
    df_qual = pd.read_csv('rmpCapstoneQual.csv', header=None)
    df_tags = pd.read_csv('rmpCapstoneTags.csv', header=None)
except FileNotFoundError:
    print("Error: CSV files not found. Please ensure rmpCapstoneNum.csv, rmpCapstoneQual.csv, and rmpCapstoneTags.csv are in the same directory.")
    exit()

# Rename columns based on PDF spec
df_num.columns = [
    'AvgRating', 'AvgDifficulty', 'NumRatings', 'Pepper', 
    'PropTakeAgain', 'NumOnlineRatings', 'Male', 'Female'
]

df_qual.columns = ['Major', 'University', 'State']

# Tag columns as listed in the PDF
tag_cols = [
    "Tough grader", "Good feedback", "Respected", "Lots to read", "Participation matters",
    "Don't skip class", "Lots of homework", "Inspirational", "Pop quizzes!", "Accessible",
    "So many papers", "Clear grading", "Hilarious", "Test heavy", "Graded by few things",
    "Amazing lectures", "Caring", "Extra credit", "Group projects", "Lecture heavy"
]
df_tags.columns = tag_cols

# Combine all dataframes
df = pd.concat([df_num, df_qual, df_tags], axis=1)

# --- Gender Handling ---
# PDF: "7: Male gender... 8: Female..."
# We create a single 'Gender' column for analysis.
# Initialize with None (object type) to avoid FutureWarning about incompatible dtypes
df['Gender'] = None
df.loc[(df['Male'] == 1) & (df['Female'] == 0), 'Gender'] = 'Male'
df.loc[(df['Male'] == 0) & (df['Female'] == 1), 'Gender'] = 'Female'

print("--- Data Loaded & Integrated ---")
print(f"Total Rows: {len(df)}")
print("Preview:")
print(df.head())

# --- Part 2: Data Cleaning for Tasks 4-6 (Gender Analysis) ---

# 1. Filtering Valid Data
# Drop records with undefined gender (essential for Tasks 4-6)
# Drop records with missing AvgDifficulty (essential for Task 5)
df_clean = df.dropna(subset=['Gender', 'AvgDifficulty'])

# 2. Handling "Number of Ratings" Threshold
# PDF Consideration: "Average rating is more meaningful if it is based on more ratings... 
# set a threshold (only accept data with more than k ratings as valid)... This is a judgment call."
# Decision: We set a threshold of k=5. 
# Reason: Ratings and Tags based on very few students (e.g., n=1) are highly volatile and noisy. 
# A minimum of 5 ensures a baseline of reliability for the averages and tag proportions.
MIN_RATINGS = 5
df_clean = df_clean[df_clean['NumRatings'] >= MIN_RATINGS]

# Update the main dataframe to the cleaned version for subsequent analysis
df = df_clean

print(f"--- Data Cleaned for Tasks 4-6 (NumRatings >= {MIN_RATINGS}) ---")
print(f"Total samples after cleaning: {len(df)}")
print(f"Male samples: {len(df[df['Gender'] == 'Male'])}")
print(f"Female samples: {len(df[df['Gender'] == 'Female'])}")
print(df.tail())

# --- Task 4: Gender Difference in Tags ---
print("\n--- Task 4: Gender Difference in Tags ---")

male_df = df[df['Gender'] == 'Male']
female_df = df[df['Gender'] == 'Female']

tag_results = []

for tag in tag_cols:
    # Normalize tags
    m_tags = male_df[tag] / male_df['NumRatings']
    f_tags = female_df[tag] / female_df['NumRatings']
    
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
if not os.path.exists('plots'):
    os.makedirs('plots')
plt.tight_layout()
plt.savefig('plots/task4_gender_tags.png', dpi=300)
print("Saved plot: plots/task4_gender_tags.png")
# plt.show() # Commented out for script execution

# --- Task 5: Mann-Whitney U ---
print("\n--- Task 5: Gender Difference in Difficulty ---")
m_diff = male_df['AvgDifficulty']
f_diff = female_df['AvgDifficulty']

stat_diff, p_diff = stats.mannwhitneyu(m_diff, f_diff, alternative='two-sided')
print(f"Mann-Whitney U p-value for Difficulty: {p_diff:.4f}")

# --- Visualization for Task 5 ---
plt.figure(figsize=(8, 8))
# Create a boxplot with custom colors
box = plt.boxplot([m_diff, f_diff], labels=['Male', 'Female'], patch_artist=True,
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
plt.savefig('plots/task5_difficulty_boxplot.png', dpi=300)
print("Saved plot: plots/task5_difficulty_boxplot.png")
# plt.show()

# --- Task 6: Bootstrap CI ---
print("\n--- Task 6: Bootstrap CI for Difficulty Difference ---")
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
plt.savefig('plots/task6_bootstrap_diff.png', dpi=300)
print("Saved plot: plots/task6_bootstrap_diff.png")
# plt.show()

# --- Extra Credit: Gender vs Major ---
print("\n--- Extra Credit: Gender Distribution by Major ---")
top_majors = df['Major'].value_counts().head(5).index
df_top_majors = df[df['Major'].isin(top_majors)]

contingency_table = pd.crosstab(df_top_majors['Major'], df_top_majors['Gender'])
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
plt.savefig('plots/ec_gender_major.png', dpi=300)
print("Saved plot: plots/ec_gender_major.png")
# plt.show()
