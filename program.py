import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# load
df = pd.read_csv("exercises_with_goals.csv")
df['text_blob'] = (df['name'].fillna('') + ' ' +
                   df['target'].fillna('') + ' ' +
                   df['instructions/0'].fillna(''))

# simple parsing for multi-values
df['equipment'] = df['equipment'].fillna('body weight').str.lower()
df['bodyPart'] = df['bodyPart'].fillna('').str.lower()
df['target'] = df['target'].fillna('').str.lower()

# TF-IDF
tf = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
X_text = tf.fit_transform(df['text_blob'])

# Multi-hot for equipment & bodyPart
mlb_e = MultiLabelBinarizer()
equip_lists = df['equipment'].str.split(',').apply(lambda lst: [s.strip() for s in lst])
X_equip = mlb_e.fit_transform(equip_lists)

mlb_bp = MultiLabelBinarizer()
bp_lists = df['bodyPart'].str.split(',').apply(lambda lst: [s.strip() for s in lst])
X_bp = mlb_bp.fit_transform(bp_lists)

# Combine features (dense)
from scipy.sparse import hstack
X = hstack([X_text, X_equip, X_bp]).tocsr()  # sparse matrix

# Example user profile -> vector
def build_user_vector(user_profile):
    # user_profile: {goals: ['muscle_gain'], equipment: ['body weight', 'dumbbell'], focus: ['chest'], level: 'beginner'}
    # text part: craft a pseudo-document
    text = " ".join(user_profile.get('goals',[])) + " " + " ".join(user_profile.get('focus',[]))
    vec_text = tf.transform([text])
    # equipment vector
    eq_list = [e.lower() for e in user_profile.get('equipment',[])]
    vec_equip = mlb_e.transform([eq_list])
    # bodypart focus vector
    bp_list = [b.lower() for b in user_profile.get('focus',[])]
    vec_bp = mlb_bp.transform([bp_list])
    from scipy.sparse import hstack
    return hstack([vec_text, vec_equip, vec_bp]).tocsr()

# scoring function to get recommendations from dropdown selections
def get_recommendations():
    """Build user profile from GUI selections and return top exercise recommendations."""
    selected_goals = [goal_listbox.get(i) for i in goal_listbox.curselection()]
    selected_equipment = [equip_listbox.get(i) for i in equip_listbox.curselection()]
    selected_muscles = [muscle_listbox.get(i) for i in muscle_listbox.curselection()]
    selected_days = int(days_var.get())
    selected_exercise_count = int(exercises_var.get())
    
    # validate selections
    if not selected_goals or not selected_equipment or not selected_muscles:
        messagebox.showerror("Input Error", "Please select at least one Goal, Equipment, and Muscle Group.")
        return
    
    # build user profile matching keys in build_user_vector
    user_profile = {
        'goals': selected_goals,
        'equipment': selected_equipment,
        'focus': selected_muscles
    }
    
    # generate recommendations
    uvec = build_user_vector(user_profile)
    scores = cosine_similarity(X, uvec).reshape(-1)
    df['score'] = scores
    
    # get top N recommendations (capped at selected exercise count)
    num_to_return = min(selected_exercise_count, len(df))
    recommendations = df.sort_values('score', ascending=False).head(num_to_return)
    
    # format output
    goals_str = ", ".join([g.replace('_', ' ').title() for g in selected_goals])
    equip_str = ", ".join([e.title() for e in selected_equipment])
    muscles_str = ", ".join([m.title() for m in selected_muscles])
    
    result_text = "WORKOUT RECOMMENDATIONS\n"
    result_text += "=" * 70 + "\n\n"
    result_text += f"TOP {num_to_return} EXERCISES\n"
    result_text += "-" * 70 + "\n"
    result_text += f"Goals:         {goals_str}\n"
    result_text += f"Equipment:     {equip_str}\n"
    result_text += f"Muscle Groups: {muscles_str}\n"
    result_text += f"Schedule:      {selected_days} days per week\n"
    result_text += f"Exercises:     {num_to_return} per week\n"
    result_text += "-" * 70 + "\n\n"
    
    result_text += "HOW TO USE YOUR WORKOUT PLAN:\n"
    result_text += "• Spread these {0} exercises across {1} training days\n".format(num_to_return, selected_days)
    result_text += "• Each exercise listed includes its primary target muscle and required equipment\n"
    result_text += "• Perform 3-4 sets of 8-12 reps for strength/muscle gain; 2-3 sets of 12-15 reps for endurance\n"
    result_text += "• Rest 48-72 hours between training the same muscle group\n"
    result_text += "• Complete all prescribed exercises before adding new ones\n"
    result_text += "• Progressive overload: gradually increase weight or reps each week\n\n"
    
    result_text += "RECOMMENDED EXERCISES:\n"
    result_text += "-" * 70 + "\n"
    for idx, (i, row) in enumerate(recommendations.iterrows(), 1):
        result_text += f"{idx}. {row['name'].upper()}\n"
        result_text += f"   Target: {row['target'].title()} | Equipment: {row['equipment'].title()}\n"
        if pd.notna(row.get('instructions/0', '')):
            instructions = str(row['instructions/0']).strip()
            if instructions and instructions.lower() != 'nan':
                result_text += f"   Instructions: {instructions[:80]}...\n" if len(instructions) > 80 else f"   Instructions: {instructions}\n"
        result_text += "\n"
    
    # Update Text widget
    result_label.config(state=tk.NORMAL)
    result_label.delete(1.0, tk.END)
    result_label.insert(tk.END, result_text)
    result_label.config(state=tk.DISABLED)
    result_label.see(tk.BEGIN)
    return recommendations

import tkinter as tk
from tkinter import messagebox

# Create main application window
root = tk.Tk()
root.title("SET Program Advisor")
# Create and place widgets
import ast

# derive unique option lists from the dataframe
def _unique_tokens(series):
    # series contains comma-separated lists; return sorted unique tokens (lowercased)
    vals = series.dropna().astype(str).str.lower().str.split(',').explode().str.strip()
    return sorted([v for v in vals.unique() if v])

equipment_vals = _unique_tokens(df['equipment']) if 'equipment' in df.columns else []
muscles_vals = _unique_tokens(df['bodyPart']) if 'bodyPart' in df.columns else []

# goals column contains stringified Python lists like "['general_fitness','muscle_gain']"
goals_set = set()
if 'goals' in df.columns:
    for g in df['goals'].dropna().astype(str):
        try:
            parsed = ast.literal_eval(g)
            if isinstance(parsed, (list, tuple)):
                for item in parsed:
                    goals_set.add(str(item).strip().lower())
            else:
                goals_set.add(str(parsed).strip().lower())
        except Exception:
            for item in g.split(','):
                goals_set.add(item.strip().lower())
goal_vals = sorted([g for g in goals_set if g])

# reasonable defaults for days/exercises when not present in CSV
days_vals = [str(i) for i in range(1,8)]
exercise_count_vals = [str(i) for i in range(1,21)]

# Create frames for organized layout
frame_multiselect = tk.Frame(root)
frame_multiselect.grid(row=0, column=0, columnspan=10, padx=10, pady=10, sticky="nsew")

# Equipment listbox with frame
equip_frame = tk.Frame(frame_multiselect)
equip_frame.grid(row=0, column=0, padx=5, pady=5)
tk.Label(equip_frame, text="Equipment:").pack()
equip_listbox = tk.Listbox(equip_frame, selectmode=tk.MULTIPLE, height=5, width=18, exportselection=False)
for opt in equipment_vals:
    equip_listbox.insert(tk.END, opt)
equip_listbox.pack()

# Muscle Group listbox with frame
muscle_frame = tk.Frame(frame_multiselect)
muscle_frame.grid(row=0, column=1, padx=5, pady=5)
tk.Label(muscle_frame, text="Muscle Group:").pack()
muscle_listbox = tk.Listbox(muscle_frame, selectmode=tk.MULTIPLE, height=5, width=18, exportselection=False)
for opt in muscles_vals:
    muscle_listbox.insert(tk.END, opt)
muscle_listbox.pack()

# Goal(s) listbox with frame
goal_frame = tk.Frame(frame_multiselect)
goal_frame.grid(row=0, column=2, padx=5, pady=5)
tk.Label(goal_frame, text="Goal(s):").pack()
goal_listbox = tk.Listbox(goal_frame, selectmode=tk.MULTIPLE, height=5, width=18, exportselection=False)
for opt in goal_vals:
    goal_listbox.insert(tk.END, opt)
goal_listbox.pack()

# Days Per Week (single select)
days_frame = tk.Frame(frame_multiselect)
days_frame.grid(row=0, column=3, padx=5, pady=5)
tk.Label(days_frame, text="Days Per Week:").pack()
days_var = tk.StringVar()
days_options = days_vals
days_menu = tk.OptionMenu(days_frame, days_var, *days_options)
days_menu.pack()

# Number of Exercises (single select)
exercises_frame = tk.Frame(frame_multiselect)
exercises_frame.grid(row=0, column=4, padx=5, pady=5)
tk.Label(exercises_frame, text="Exercises Per Week:").pack()
exercises_var = tk.StringVar()
exercises_options = exercise_count_vals
exercises_menu = tk.OptionMenu(exercises_frame, exercises_var, *exercises_options)
exercises_menu.pack()

#tk.Label(root, text="Parameter 1 (Course):").grid(row=1, column=0, padx=10, pady=10)
#param1_var = tk.StringVar()
#param1_entry = tk.Entry(root, textvariable=param1_var)
#param1_entry.grid(row=1, column=1, padx=10, pady=10)

submit_button = tk.Button(root, text="Get Workout Plan", command=get_recommendations)
submit_button.grid(row=1, column=0, columnspan=5, padx=10, pady=10)

# Create scrollable result frame
result_frame = tk.Frame(root)
result_frame.grid(row=2, column=0, columnspan=5, padx=10, pady=10, sticky="nsew")

scrollbar = tk.Scrollbar(result_frame)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

result_label = tk.Text(result_frame, height=20, width=100, font=("Courier", 9), 
                       yscrollcommand=scrollbar.set, state=tk.DISABLED, wrap=tk.WORD)
result_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
result_label.insert(tk.END, "Select your workout preferences above and click 'Get Workout Plan'")

scrollbar.config(command=result_label.yview)

# Configure grid weights for resizing
root.grid_rowconfigure(2, weight=1)
root.grid_columnconfigure(0, weight=1)

# Run the application
root.mainloop()