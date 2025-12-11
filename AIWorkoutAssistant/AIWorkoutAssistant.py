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

# scoring
user = {'goals':['muscle_gain'], 'equipment':['body weight','dumbbell'], 'focus':['chest']}
uvec = build_user_vector(user)
scores = cosine_similarity(X, uvec).reshape(-1)
df['score'] = scores
recommendations = df.sort_values('score', ascending=False).head(20)
print(recommendations[['name','bodyPart','equipment','score']].head(10))
